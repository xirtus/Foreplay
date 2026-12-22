// SPDX-License-Identifier: MPL-2.0
//! Houdini PDG / TOPs Dependency Graph & Bounded Worker Scheduler (`foreplay-core::tops`, `MPL-2.0`, zero `unsafe`).
//!
//! Provides deterministic, content-addressed task graphs for cooking biomes,
//! `RockForge` variants, `CopBake` textures, `MlDistill` recipes, and `.fpck`
//! archive packs off the main frame thread:
//!
//! - **256-bit `MerkleHash` & `MerkleHasher`:** Canonical content addressing
//!   across nodes, attributes, and upstream work-item dependencies.
//! - **8 PDG `TopNodeKind` operators:** `Wedge`, `AttributeCreate`, `SopCook`,
//!   `CopBake`, `PartitionByAttribute`, `DynamicPartition`, `MlDistill`, `PackFpck`.
//! - **Dynamic Partitioning:** Downstream `DynamicPartition` and
//!   `PartitionByAttribute` nodes adapt cleanly to variable-length upstream
//!   work-item outputs discovered at cook time.
//! - **Selective Downstream Dirtying:** Mutating a single upstream seed or
//!   wedge value recomputes `MerkleHash`es and only re-cooks affected leaves,
//!   preserving `Cooked` cache hits on untouched branches and sibling wedge items.
//! - **Cycle Detection & Bounded Worker Execution:** Kahn/DFS cycle rejection
//!   and `std::thread::scope` parallel execution capped to `max_workers`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use thiserror::Error;

// Bump when built-in evaluation semantics or checkpoint wire format changes.
const CHECKPOINT_MAGIC: &[u8; 8] = b"FPTOPCP1";
const CHECKPOINT_HEADER_BYTES: usize = 44;
const CHECKPOINT_ITEM_BYTES: usize = 68;
const MAX_CHECKPOINT_ITEMS: usize = 65_536;

// ============================================================================
// 1. Deterministic 256-bit MerkleHash & MerkleHasher
// ============================================================================

/// Deterministic 256-bit content-addressed Merkle digest (`[u64; 4]`).
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MerkleHash(pub [u64; 4]);

impl MerkleHash {
    /// Zero sentinel digest.
    pub const ZERO: Self = Self([0; 4]);

    /// Formats as lowercase 64-character hexadecimal string.
    #[must_use]
    pub fn to_hex(self) -> String {
        format!(
            "{:016x}{:016x}{:016x}{:016x}",
            self.0[0], self.0[1], self.0[2], self.0[3]
        )
    }
}

impl fmt::Debug for MerkleHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MerkleHash({})", self.to_hex())
    }
}

impl fmt::Display for MerkleHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// Deterministic 256-bit ARX sponge hasher for PDG nodes and work items.
#[derive(Clone, Debug)]
pub struct MerkleHasher {
    state: [u64; 4],
    lane: usize,
    total_words: u64,
}

impl Default for MerkleHasher {
    fn default() -> Self {
        Self::new(b"fp-tops-merkle-v1")
    }
}

impl MerkleHasher {
    /// Initializes a domain-separated 256-bit Merkle hasher.
    #[must_use]
    pub fn new(domain: &[u8]) -> Self {
        let mut h = Self {
            state: [
                0x243F_6A88_85A3_08D3,
                0x1319_8A2E_0370_7344,
                0xA409_3822_299F_31D0,
                0x082E_FA98_EC4E_6C89,
            ],
            lane: 0,
            total_words: 0,
        };
        h.write_bytes(domain);
        h
    }

    #[inline]
    fn permute_rounds(&mut self, rounds: usize) {
        let s = &mut self.state;
        for r in 0..rounds {
            let k = 0x9E37_79B9_7F4A_7C15_u64
                .wrapping_add((r as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
            s[0] = s[0].wrapping_add(s[1]).wrapping_add(k);
            s[3] = (s[3] ^ s[0]).rotate_left(32);
            s[2] = s[2].wrapping_add(s[3]);
            s[1] = (s[1] ^ s[2]).rotate_left(24);

            s[0] = s[0].wrapping_add(s[1]);
            s[3] = (s[3] ^ s[0]).rotate_left(16);
            s[2] = s[2].wrapping_add(s[3]);
            s[1] = (s[1] ^ s[2]).rotate_left(63);

            s[0] = s[0].wrapping_mul(0x94D0_49BB_1331_11EB);
            s[2] = s[2].wrapping_mul(0xBF58_476D_1CE4_E5B9);
            s.swap(1, 3);
        }
    }

    /// Mixes one `u64` word into the 256-bit sponge.
    pub fn write_u64(&mut self, v: u64) {
        self.state[self.lane] ^= v;
        self.lane = (self.lane + 1) & 3;
        self.total_words = self.total_words.wrapping_add(1);
        if self.lane == 0 {
            self.permute_rounds(2);
        }
    }

    /// Mixes one `i64` word.
    #[inline]
    pub fn write_i64(&mut self, v: i64) {
        self.write_u64(v as u64);
    }

    /// Mixes one `u32` value.
    #[inline]
    pub fn write_u32(&mut self, v: u32) {
        self.write_u64(u64::from(v) | 0xA5A5_0000_0000_0000);
    }

    /// Mixes one `u8` tag.
    #[inline]
    pub fn write_u8(&mut self, v: u8) {
        self.write_u64(u64::from(v) | 0x5A00_0000_0000_0000);
    }

    /// Mixes one `bool`.
    #[inline]
    pub fn write_bool(&mut self, v: bool) {
        self.write_u8(u8::from(v));
    }

    /// Canonicalizes `-0.0 -> +0.0` and NaNs before hashing `f32`.
    #[inline]
    pub fn write_f32(&mut self, v: f32) {
        let bits = if v.is_nan() {
            0x7FC0_0000
        } else if v == 0.0 {
            0
        } else {
            v.to_bits()
        };
        self.write_u32(bits);
    }

    /// Hashes a length-prefixed byte slice.
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.write_u64(bytes.len() as u64);
        for chunk in bytes.chunks(8) {
            let mut buf = [0_u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            self.write_u64(u64::from_le_bytes(buf));
        }
    }

    /// Hashes a length-prefixed UTF-8 string.
    #[inline]
    pub fn write_str(&mut self, s: &str) {
        self.write_bytes(s.as_bytes());
    }

    /// Folds an upstream [`MerkleHash`] into the sponge.
    pub fn write_hash(&mut self, h: MerkleHash) {
        for word in h.0 {
            self.write_u64(word);
        }
    }

    /// Finalizes and returns the 256-bit [`MerkleHash`].
    #[must_use]
    pub fn finish(mut self) -> MerkleHash {
        self.write_u64(self.total_words ^ 0xDEAD_BEEF_CAFE_BABE);
        self.permute_rounds(8);
        MerkleHash(self.state)
    }
}

// ============================================================================
// 2. Identifiers, Attributes, Node Kinds & Errors
// ============================================================================

/// Strongly typed TOPs node handle.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct TopNodeId(pub u32);

/// Strongly typed TOPs [`WorkItem`] handle.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct WorkItemId(pub u64);

/// Attribute value carried by PDG [`WorkItem`]s and [`TopNodeKind`] parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TopAttrValue {
    Int(i64),
    Float(f32),
    Bool(bool),
    Str(String),
    Vec3([f32; 3]),
    Bytes(Vec<u8>),
}

impl TopAttrValue {
    /// Folds this attribute value deterministically into `h`.
    pub fn hash_into(&self, h: &mut MerkleHasher) {
        match self {
            Self::Int(v) => {
                h.write_u8(1);
                h.write_i64(*v);
            }
            Self::Float(v) => {
                h.write_u8(2);
                h.write_f32(*v);
            }
            Self::Bool(v) => {
                h.write_u8(3);
                h.write_bool(*v);
            }
            Self::Str(s) => {
                h.write_u8(4);
                h.write_str(s);
            }
            Self::Vec3(v) => {
                h.write_u8(5);
                h.write_f32(v[0]);
                h.write_f32(v[1]);
                h.write_f32(v[2]);
            }
            Self::Bytes(b) => {
                h.write_u8(6);
                h.write_bytes(b);
            }
        }
    }

    /// Canonical string key for attribute partitioning.
    #[must_use]
    pub fn as_partition_key(&self) -> String {
        match self {
            Self::Int(v) => format!("i:{v}"),
            Self::Float(v) => format!("f:{:.6}", if *v == 0.0 { 0.0 } else { *v }),
            Self::Bool(v) => format!("b:{v}"),
            Self::Str(s) => format!("s:{s}"),
            Self::Vec3(v) => format!("v:{:.4},{:.4},{:.4}", v[0], v[1], v[2]),
            Self::Bytes(b) => {
                let mut h = MerkleHasher::new(b"top-attr-bytes");
                h.write_bytes(b);
                format!("x:{}", h.finish().to_hex())
            }
        }
    }
}

/// Houdini PDG / TOPs node operators.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TopNodeKind {
    /// Expands each upstream item (or root) into `values.len()` parameter wedges.
    Wedge {
        attribute: String,
        values: Vec<TopAttrValue>,
    },
    /// Sets or overrides an attribute on every upstream work item.
    AttributeCreate { name: String, value: TopAttrValue },
    /// Cooks a geometry / `RockForge` / `SopDag` task per work item.
    SopCook {
        op_name: String,
        params: BTreeMap<String, TopAttrValue>,
    },
    /// Evaluates a GPU/CPU 2D/3D COPs heightfield/PBR bake task.
    CopBake {
        channel_name: String,
        resolution: [u32; 2],
        params: BTreeMap<String, TopAttrValue>,
    },
    /// Partitions upstream work items by matching values of `attribute`.
    PartitionByAttribute { attribute: String },
    /// Dynamically partitions variable-count upstream items into buckets of `group_size`
    /// (optionally scoped by `key_attr`).
    DynamicPartition {
        group_size: usize,
        key_attr: Option<String>,
    },
    /// Distills upstream geometry/materials into compact ML / KAN / `.fhda` recipes.
    MlDistill {
        model_tag: String,
        target_error: f32,
    },
    /// Packs cooked artifacts into a deterministic `.fpck` bundle.
    PackFpck { archive_name: String },
}

impl TopNodeKind {
    /// Folds the canonical node operator and parameters into `h`.
    pub fn hash_into(&self, h: &mut MerkleHasher) {
        match self {
            Self::Wedge { attribute, values } => {
                h.write_u8(10);
                h.write_str(attribute);
                h.write_u64(values.len() as u64);
                for v in values {
                    v.hash_into(h);
                }
            }
            Self::AttributeCreate { name, value } => {
                h.write_u8(11);
                h.write_str(name);
                value.hash_into(h);
            }
            Self::SopCook { op_name, params } => {
                h.write_u8(12);
                h.write_str(op_name);
                hash_attr_map(params, h);
            }
            Self::CopBake {
                channel_name,
                resolution,
                params,
            } => {
                h.write_u8(13);
                h.write_str(channel_name);
                h.write_u32(resolution[0]);
                h.write_u32(resolution[1]);
                hash_attr_map(params, h);
            }
            Self::PartitionByAttribute { attribute } => {
                h.write_u8(14);
                h.write_str(attribute);
            }
            Self::DynamicPartition {
                group_size,
                key_attr,
            } => {
                h.write_u8(15);
                h.write_u64(*group_size as u64);
                h.write_bool(key_attr.is_some());
                if let Some(k) = key_attr {
                    h.write_str(k);
                }
            }
            Self::MlDistill {
                model_tag,
                target_error,
            } => {
                h.write_u8(16);
                h.write_str(model_tag);
                h.write_f32(*target_error);
            }
            Self::PackFpck { archive_name } => {
                h.write_u8(17);
                h.write_str(archive_name);
            }
        }
    }
}

fn hash_attr_map(map: &BTreeMap<String, TopAttrValue>, h: &mut MerkleHasher) {
    h.write_u64(map.len() as u64);
    for (k, v) in map {
        h.write_str(k);
        v.hash_into(h);
    }
}

/// Errors emitted by [`TopScheduler`].
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum TopError {
    #[error("unknown TOP node id {0:?}")]
    UnknownNode(TopNodeId),
    #[error("cycle detected involving TOP node {0:?}")]
    CycleDetected(TopNodeId),
    #[error("one or more TOP work items failed during cook: {0}")]
    CookFailed(String),
    #[error("invalid TOP checkpoint: {0}")]
    InvalidCheckpoint(&'static str),
}

// ============================================================================
// 3. WorkItem, Payloads & Custom Off-Thread Executors
// ============================================================================

/// Execution lifecycle state of a PDG [`WorkItem`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkItemState {
    Dirty,
    Cooking,
    Cooked,
    Failed(String),
}

/// Cooked data payload produced by a [`WorkItem`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TopWorkPayload {
    pub digest: MerkleHash,
    pub bytes: Vec<u8>,
    pub tags: BTreeMap<String, TopAttrValue>,
}

/// Output emitted by a [`TopCookHandler`] (a single task may emit `0..N` dynamic outputs!).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TopWorkOutput {
    pub attributes: BTreeMap<String, TopAttrValue>,
    pub payload: TopWorkPayload,
}

/// Thread-safe custom work-item executor supporting `0..N` dynamic outputs per input work item.
pub type TopCookHandler = Arc<
    dyn Fn(&TopNodeKind, &WorkItem, &[&WorkItem]) -> Result<Vec<TopWorkOutput>, String>
        + Send
        + Sync,
>;

/// Single dependency-tracked unit of work inside a [`TopNode`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorkItem {
    pub id: WorkItemId,
    pub node_id: TopNodeId,
    pub index: usize,
    pub parent_ids: Vec<WorkItemId>,
    pub attributes: BTreeMap<String, TopAttrValue>,
    /// 256-bit Merkle hash over `(node_kind_hash, upstream_output_hashes, attributes)`.
    pub input_hash: MerkleHash,
    /// 256-bit Merkle hash of the produced payload + dynamic outputs (when cooked).
    pub output_hash: Option<MerkleHash>,
    pub state: WorkItemState,
    pub payload: Option<TopWorkPayload>,
    /// Dynamic child outputs produced when a single work item fans out at runtime.
    pub dynamic_outputs: Vec<TopWorkOutput>,
}

/// Node inside a [`TopScheduler`] PDG dependency graph.
#[derive(Clone)]
pub struct TopNode {
    pub id: TopNodeId,
    pub name: String,
    pub kind: TopNodeKind,
    pub inputs: Vec<TopNodeId>,
    pub dirty: bool,
    pub node_hash: MerkleHash,
    pub work_items: Vec<WorkItemId>,
    pub custom_handler: Option<TopCookHandler>,
}

impl fmt::Debug for TopNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TopNode")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("kind", &self.kind)
            .field("inputs", &self.inputs)
            .field("dirty", &self.dirty)
            .field("node_hash", &self.node_hash)
            .field("work_items", &self.work_items)
            .field("has_custom_handler", &self.custom_handler.is_some())
            .finish()
    }
}

/// Cook telemetry returned by [`TopScheduler::cook_all`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopCookStats {
    pub nodes_evaluated: usize,
    pub items_cooked: usize,
    pub items_cached: usize,
    pub dynamic_items_emitted: usize,
    pub max_workers_used: usize,
}

// ============================================================================
// 4. TopScheduler (Cycle Detection, Selective Dirtying, Dynamic Partitioning, Bounded Workers)
// ============================================================================

/// Houdini PDG / TOPs scheduler managing node dependencies, deterministic
/// `MerkleHash` caching, selective dirty propagation, dynamic partitioning,
/// and bounded off-thread worker execution.
#[derive(Clone, Debug, Default)]
pub struct TopScheduler {
    nodes: Vec<TopNode>,
    work_items: BTreeMap<WorkItemId, WorkItem>,
    next_work_item_id: u64,
    restored_builtins: BTreeMap<(TopNodeId, MerkleHash), MerkleHash>,
}

impl TopScheduler {
    /// Creates an empty [`TopScheduler`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            work_items: BTreeMap::new(),
            next_work_item_id: 1,
            restored_builtins: BTreeMap::new(),
        }
    }

    /// Exports completed, deterministic built-in work from the current graph.
    ///
    /// Custom handlers and any nodes that depend on them are excluded. The caller
    /// owns storage and chooses when to write the bytes.
    pub fn export_cook_checkpoint(&self) -> Result<Vec<u8>, TopError> {
        let eligible = self.checkpoint_eligible_nodes()?;
        let mut entries = BTreeMap::new();
        for node in &self.nodes {
            if node.dirty || !eligible[node.id.0 as usize] {
                continue;
            }
            for item in self.node_work_items(node.id) {
                if item.state == WorkItemState::Cooked
                    && let Some(payload) = &item.payload
                {
                    entries.insert((node.id, item.input_hash), payload.digest);
                    if entries.len() > MAX_CHECKPOINT_ITEMS {
                        return Err(TopError::InvalidCheckpoint("too many completed work items"));
                    }
                }
            }
        }
        let mut bytes =
            Vec::with_capacity(CHECKPOINT_HEADER_BYTES + entries.len() * CHECKPOINT_ITEM_BYTES);
        bytes.extend_from_slice(CHECKPOINT_MAGIC);
        bytes.extend(hash_bytes_le(self.checkpoint_graph_hash()));
        bytes.extend((entries.len() as u32).to_le_bytes());
        for ((node, input_hash), payload_digest) in entries {
            bytes.extend(node.0.to_le_bytes());
            bytes.extend(hash_bytes_le(input_hash));
            bytes.extend(hash_bytes_le(payload_digest));
        }
        Ok(bytes)
    }

    /// Stages an exact-graph checkpoint on a scheduler before its first cook.
    ///
    /// The normal cook validates each candidate against the planned inputs and
    /// current deterministic executor. Invalid candidates are cooked as usual.
    pub fn import_cook_checkpoint(&mut self, bytes: &[u8]) -> Result<usize, TopError> {
        if !self.work_items.is_empty() {
            return Err(TopError::InvalidCheckpoint(
                "import requires an uncooked scheduler",
            ));
        }
        if bytes.len() < CHECKPOINT_HEADER_BYTES || !bytes.starts_with(CHECKPOINT_MAGIC) {
            return Err(TopError::InvalidCheckpoint("invalid format or version"));
        }
        if checkpoint_read_hash(&bytes[8..40]) != self.checkpoint_graph_hash() {
            return Err(TopError::InvalidCheckpoint(
                "graph differs from the checkpoint",
            ));
        }
        let count = u32::from_le_bytes(bytes[40..44].try_into().unwrap()) as usize;
        if count > MAX_CHECKPOINT_ITEMS
            || bytes.len() != CHECKPOINT_HEADER_BYTES + count * CHECKPOINT_ITEM_BYTES
        {
            return Err(TopError::InvalidCheckpoint("invalid work item count"));
        }
        let eligible = self.checkpoint_eligible_nodes()?;
        let mut restored = BTreeMap::new();
        for entry in bytes[CHECKPOINT_HEADER_BYTES..].chunks_exact(CHECKPOINT_ITEM_BYTES) {
            let node = TopNodeId(u32::from_le_bytes(entry[..4].try_into().unwrap()));
            if eligible.get(node.0 as usize) != Some(&true) {
                return Err(TopError::InvalidCheckpoint(
                    "work item is outside the built-in graph",
                ));
            }
            let input = checkpoint_read_hash(&entry[4..36]);
            let digest = checkpoint_read_hash(&entry[36..68]);
            if restored.insert((node, input), digest).is_some() {
                return Err(TopError::InvalidCheckpoint("duplicate work item"));
            }
        }
        self.restored_builtins = restored;
        Ok(count)
    }

    fn checkpoint_graph_hash(&self) -> MerkleHash {
        let mut hash = MerkleHasher::new(b"top-cook-checkpoint-graph-v1");
        hash.write_u64(self.nodes.len() as u64);
        for node in &self.nodes {
            hash.write_str(&node.name);
            hash.write_hash(node.node_hash);
            hash.write_u64(node.inputs.len() as u64);
            for parent in &node.inputs {
                hash.write_u32(parent.0);
            }
        }
        hash.finish()
    }

    fn checkpoint_eligible_nodes(&self) -> Result<Vec<bool>, TopError> {
        let mut eligible = vec![false; self.nodes.len()];
        for id in self.topological_order()? {
            let index = id.0 as usize;
            let node = &self.nodes[index];
            eligible[index] = node.custom_handler.is_none()
                && node.inputs.iter().all(|parent| eligible[parent.0 as usize]);
        }
        Ok(eligible)
    }

    /// Adds a new [`TopNode`] with no inputs initially and returns its [`TopNodeId`].
    pub fn add_node(&mut self, name: impl Into<String>, kind: TopNodeKind) -> TopNodeId {
        self.restored_builtins.clear();
        let id = TopNodeId(self.nodes.len() as u32);
        let mut h = MerkleHasher::new(b"top-node-v1");
        kind.hash_into(&mut h);
        let node_hash = h.finish();
        self.nodes.push(TopNode {
            id,
            name: name.into(),
            kind,
            inputs: Vec::new(),
            dirty: true,
            node_hash,
            work_items: Vec::new(),
            custom_handler: None,
        });
        id
    }

    /// Attaches a custom off-thread cook executor to `node_id`.
    pub fn set_custom_handler(
        &mut self,
        node_id: TopNodeId,
        handler: TopCookHandler,
    ) -> Result<(), TopError> {
        let node = self
            .nodes
            .get_mut(node_id.0 as usize)
            .ok_or(TopError::UnknownNode(node_id))?;
        self.restored_builtins.clear();
        node.custom_handler = Some(handler);
        node.dirty = true;
        self.recompute_merkle_and_dirty();
        Ok(())
    }

    /// Connects `upstream -> downstream`, rejecting cycles immediately.
    pub fn add_edge(&mut self, upstream: TopNodeId, downstream: TopNodeId) -> Result<(), TopError> {
        if (upstream.0 as usize) >= self.nodes.len() {
            return Err(TopError::UnknownNode(upstream));
        }
        if (downstream.0 as usize) >= self.nodes.len() {
            return Err(TopError::UnknownNode(downstream));
        }
        if upstream == downstream {
            return Err(TopError::CycleDetected(downstream));
        }
        if !self.nodes[downstream.0 as usize].inputs.contains(&upstream) {
            self.nodes[downstream.0 as usize].inputs.push(upstream);
        }
        if let Err(e) = self.topological_order() {
            // Roll back edge so the graph never stays cyclic
            self.nodes[downstream.0 as usize]
                .inputs
                .retain(|&id| id != upstream);
            return Err(e);
        }
        self.restored_builtins.clear();
        self.nodes[downstream.0 as usize].dirty = true;
        self.recompute_merkle_and_dirty();
        Ok(())
    }

    /// Updates a node's [`TopNodeKind`] and selectively marks only affected downstream
    /// branches dirty (leaving sibling branches untouched if their `MerkleHash` did not change).
    pub fn set_node_kind(&mut self, node_id: TopNodeId, kind: TopNodeKind) -> Result<(), TopError> {
        let idx = node_id.0 as usize;
        if idx >= self.nodes.len() {
            return Err(TopError::UnknownNode(node_id));
        }
        self.restored_builtins.clear();
        self.nodes[idx].kind = kind;
        self.recompute_merkle_and_dirty();
        Ok(())
    }

    /// Returns a reference to node `id`.
    #[must_use]
    pub fn node(&self, id: TopNodeId) -> Option<&TopNode> {
        self.nodes.get(id.0 as usize)
    }

    /// Returns a reference to work item `id`.
    #[must_use]
    pub fn work_item(&self, id: WorkItemId) -> Option<&WorkItem> {
        self.work_items.get(&id)
    }

    /// Returns all [`WorkItem`]s belonging to `node_id`.
    #[must_use]
    pub fn node_work_items(&self, node_id: TopNodeId) -> Vec<&WorkItem> {
        self.nodes
            .get(node_id.0 as usize)
            .map(|n| {
                n.work_items
                    .iter()
                    .filter_map(|id| self.work_items.get(id))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Validates that the dependency graph is a DAG and returns nodes in topological order.
    pub fn topological_order(&self) -> Result<Vec<TopNodeId>, TopError> {
        let n = self.nodes.len();
        let mut in_deg = vec![0_usize; n];
        let mut adj = vec![Vec::<usize>::new(); n];

        for (dst_idx, node) in self.nodes.iter().enumerate() {
            for &src in &node.inputs {
                let src_idx = src.0 as usize;
                if src_idx >= n {
                    return Err(TopError::UnknownNode(src));
                }
                adj[src_idx].push(dst_idx);
                in_deg[dst_idx] += 1;
            }
        }

        let mut queue = VecDeque::new();
        for (i, &deg) in in_deg.iter().enumerate() {
            if deg == 0 {
                queue.push_back(i);
            }
        }

        let mut order = Vec::with_capacity(n);
        while let Some(u) = queue.pop_front() {
            order.push(TopNodeId(u as u32));
            for &v in &adj[u] {
                in_deg[v] -= 1;
                if in_deg[v] == 0 {
                    queue.push_back(v);
                }
            }
        }

        if order.len() != n {
            let cyc = in_deg
                .iter()
                .enumerate()
                .find(|(_, d)| **d > 0)
                .map_or(TopNodeId(0), |(i, _)| TopNodeId(i as u32));
            return Err(TopError::CycleDetected(cyc));
        }
        Ok(order)
    }

    /// Recomputes deterministic `MerkleHash`es in topological order and selectively
    /// marks ONLY nodes whose hash actually changed as `dirty = true`.
    fn recompute_merkle_and_dirty(&mut self) {
        let Ok(order) = self.topological_order() else {
            return;
        };
        for node_id in order {
            let idx = node_id.0 as usize;
            let mut h = MerkleHasher::new(b"top-node-v1");
            self.nodes[idx].kind.hash_into(&mut h);
            let mut sorted_inputs = self.nodes[idx].inputs.clone();
            sorted_inputs.sort_unstable();
            for &inp in &sorted_inputs {
                h.write_u32(inp.0);
                h.write_hash(self.nodes[inp.0 as usize].node_hash);
            }
            if self.nodes[idx].custom_handler.is_some() {
                h.write_u8(0xAA);
            }
            let new_hash = h.finish();
            if new_hash != self.nodes[idx].node_hash {
                self.nodes[idx].node_hash = new_hash;
                self.nodes[idx].dirty = true;
            }
        }
    }

    /// Cooks all dirty nodes and work items across up to `max_workers` OS worker threads,
    /// reusing any cached [`WorkItem`] whose 256-bit `input_hash` matches a previous cook.
    pub fn cook_all(&mut self, max_workers: usize) -> Result<TopCookStats, TopError> {
        let order = self.topological_order()?;
        let worker_cap = max_workers.clamp(1, 32);
        let mut stats = TopCookStats {
            max_workers_used: worker_cap,
            ..Default::default()
        };

        for node_id in order {
            let idx = node_id.0 as usize;
            let upstream_dirty = self.nodes[idx]
                .inputs
                .iter()
                .any(|&u| self.nodes[u.0 as usize].dirty);

            // Check if node is already completely clean and cached
            if !self.nodes[idx].dirty && !upstream_dirty && !self.nodes[idx].work_items.is_empty() {
                let all_cooked = self.nodes[idx].work_items.iter().all(|id| {
                    self.work_items
                        .get(id)
                        .is_some_and(|w| w.state == WorkItemState::Cooked)
                });
                if all_cooked {
                    stats.items_cached += self.nodes[idx].work_items.len();
                    continue;
                }
            }

            stats.nodes_evaluated += 1;
            let existing_by_hash: BTreeMap<MerkleHash, WorkItem> = self.nodes[idx]
                .work_items
                .iter()
                .filter_map(|id| self.work_items.get(id))
                .filter(|w| w.state == WorkItemState::Cooked && w.output_hash.is_some())
                .map(|w| (w.input_hash, w.clone()))
                .collect();

            // Gather upstream items (expanding any dynamic outputs emitted by upstream tasks)
            let upstream_items = self.collect_expanded_upstream_items(node_id);
            let planned = self.plan_node_work_items(node_id, &upstream_items);

            // Match planned work items against cached ones by exact 256-bit `input_hash`
            let mut node_item_ids = Vec::with_capacity(planned.len());
            let mut to_execute: Vec<(WorkItem, Vec<WorkItem>)> = Vec::new();

            for mut item in planned {
                if let Some(cached) = existing_by_hash.get(&item.input_hash) {
                    item.output_hash = cached.output_hash;
                    item.state = WorkItemState::Cooked;
                    item.payload = cached.payload.clone();
                    item.dynamic_outputs = cached.dynamic_outputs.clone();
                    stats.items_cached += 1;
                    stats.dynamic_items_emitted += item.dynamic_outputs.len();
                    let wid = item.id;
                    self.work_items.insert(wid, item);
                    node_item_ids.push(wid);
                } else if let Some(&digest) =
                    self.restored_builtins.get(&(node_id, item.input_hash))
                    && digest
                        == builtin_work_digest(
                            &self.nodes[idx].kind,
                            &item,
                            item.parent_ids
                                .iter()
                                .filter_map(|id| self.work_items.get(id)),
                        )
                {
                    item.output_hash = Some(work_output_hash(digest, &[]));
                    item.payload = Some(builtin_work_payload(&item, digest));
                    item.state = WorkItemState::Cooked;
                    stats.items_cached += 1;
                    node_item_ids.push(item.id);
                    self.work_items.insert(item.id, item);
                } else {
                    let parents: Vec<WorkItem> = item
                        .parent_ids
                        .iter()
                        .filter_map(|pid| self.work_items.get(pid).cloned())
                        .collect();
                    let wid = item.id;
                    item.state = WorkItemState::Cooking;
                    self.work_items.insert(wid, item.clone());
                    node_item_ids.push(wid);
                    to_execute.push((item, parents));
                }
            }

            // Bounded off-thread parallel execution over `to_execute`
            if !to_execute.is_empty() {
                let node_kind = self.nodes[idx].kind.clone();
                let handler = self.nodes[idx].custom_handler.clone();
                let actual_workers = worker_cap.min(to_execute.len()).max(1);
                let chunk_size = to_execute.len().div_ceil(actual_workers);

                type WorkerItemResult =
                    Result<(WorkItemId, TopWorkPayload, Vec<TopWorkOutput>), String>;
                let results: Vec<WorkerItemResult> = std::thread::scope(|scope| {
                    let mut handles = Vec::new();
                    for chunk in to_execute.chunks(chunk_size) {
                        let kind_ref = &node_kind;
                        let handler_ref = &handler;
                        handles.push(scope.spawn(move || {
                            let mut local_res = Vec::with_capacity(chunk.len());
                            for (item, parents) in chunk {
                                let parent_refs: Vec<&WorkItem> = parents.iter().collect();
                                let exec = execute_work_item(
                                    kind_ref,
                                    item,
                                    &parent_refs,
                                    handler_ref.as_ref(),
                                );
                                local_res.push(exec.map(|(p, dyn_out)| (item.id, p, dyn_out)));
                            }
                            local_res
                        }));
                    }
                    let mut all = Vec::with_capacity(to_execute.len());
                    for h in handles {
                        match h.join() {
                            Ok(part) => all.extend(part),
                            Err(_) => all.push(Err("TOP worker thread panicked".into())),
                        }
                    }
                    all
                });

                for res in results {
                    match res {
                        Ok((wid, payload, dyn_outputs)) => {
                            let out_hash = work_output_hash(payload.digest, &dyn_outputs);
                            stats.items_cooked += 1;
                            stats.dynamic_items_emitted += dyn_outputs.len();
                            if let Some(slot) = self.work_items.get_mut(&wid) {
                                slot.output_hash = Some(out_hash);
                                slot.payload = Some(payload);
                                slot.dynamic_outputs = dyn_outputs;
                                slot.state = WorkItemState::Cooked;
                            }
                        }
                        Err(msg) => {
                            return Err(TopError::CookFailed(msg));
                        }
                    }
                }
            }

            // Clean up obsolete work items previously owned by this node
            let keep: BTreeSet<WorkItemId> = node_item_ids.iter().copied().collect();
            let old_ids = std::mem::replace(&mut self.nodes[idx].work_items, node_item_ids);
            for old_id in old_ids {
                if !keep.contains(&old_id) {
                    self.work_items.remove(&old_id);
                }
            }
            self.nodes[idx].dirty = false;
        }

        self.restored_builtins.clear();
        Ok(stats)
    }

    fn alloc_work_item_id(&mut self) -> WorkItemId {
        let id = WorkItemId(self.next_work_item_id);
        self.next_work_item_id += 1;
        id
    }

    /// Collects upstream items, flattening any `dynamic_outputs` into virtual item views
    /// so `DynamicPartition` / `PartitionByAttribute` see the true runtime item count!
    fn collect_expanded_upstream_items(&self, node_id: TopNodeId) -> Vec<ExpandedUpstreamItem> {
        let inputs = &self.nodes[node_id.0 as usize].inputs;
        let mut out = Vec::new();
        for &inp_id in inputs {
            let inp_node = &self.nodes[inp_id.0 as usize];
            for &wid in &inp_node.work_items {
                if let Some(item) = self.work_items.get(&wid) {
                    if item.dynamic_outputs.is_empty() {
                        out.push(ExpandedUpstreamItem {
                            parent_id: wid,
                            attributes: item.attributes.clone(),
                            upstream_hash: item.output_hash.unwrap_or(item.input_hash),
                        });
                    } else {
                        for (dyn_idx, dyn_out) in item.dynamic_outputs.iter().enumerate() {
                            let mut merged = item.attributes.clone();
                            for (k, v) in &dyn_out.attributes {
                                merged.insert(k.clone(), v.clone());
                            }
                            let mut h = MerkleHasher::new(b"top-dyn-view");
                            h.write_hash(item.output_hash.unwrap_or(item.input_hash));
                            h.write_u64(dyn_idx as u64);
                            h.write_hash(dyn_out.payload.digest);
                            out.push(ExpandedUpstreamItem {
                                parent_id: wid,
                                attributes: merged,
                                upstream_hash: h.finish(),
                            });
                        }
                    }
                }
            }
        }
        out
    }

    fn plan_node_work_items(
        &mut self,
        node_id: TopNodeId,
        upstream: &[ExpandedUpstreamItem],
    ) -> Vec<WorkItem> {
        let kind = self.nodes[node_id.0 as usize].kind.clone();
        let node_hash = self.nodes[node_id.0 as usize].node_hash;
        let mut planned = Vec::new();

        match kind {
            TopNodeKind::Wedge {
                ref attribute,
                ref values,
            } => {
                if upstream.is_empty() {
                    for (idx, val) in values.iter().enumerate() {
                        let mut attrs = BTreeMap::new();
                        attrs.insert(attribute.clone(), val.clone());
                        attrs.insert("wedge_index".into(), TopAttrValue::Int(idx as i64));
                        let input_hash = compute_item_input_hash(&kind, &[], &attrs);
                        planned.push(WorkItem {
                            id: self.alloc_work_item_id(),
                            node_id,
                            index: idx,
                            parent_ids: Vec::new(),
                            attributes: attrs,
                            input_hash,
                            output_hash: None,
                            state: WorkItemState::Dirty,
                            payload: None,
                            dynamic_outputs: Vec::new(),
                        });
                    }
                } else {
                    let mut idx = 0_usize;
                    for up in upstream {
                        for val in values {
                            let mut attrs = up.attributes.clone();
                            attrs.insert(attribute.clone(), val.clone());
                            attrs.insert("wedge_index".into(), TopAttrValue::Int(idx as i64));
                            let input_hash =
                                compute_item_input_hash(&kind, &[up.upstream_hash], &attrs);
                            planned.push(WorkItem {
                                id: self.alloc_work_item_id(),
                                node_id,
                                index: idx,
                                parent_ids: vec![up.parent_id],
                                attributes: attrs,
                                input_hash,
                                output_hash: None,
                                state: WorkItemState::Dirty,
                                payload: None,
                                dynamic_outputs: Vec::new(),
                            });
                            idx += 1;
                        }
                    }
                }
            }
            TopNodeKind::PartitionByAttribute { ref attribute } => {
                let mut groups: BTreeMap<String, Vec<&ExpandedUpstreamItem>> = BTreeMap::new();
                for up in upstream {
                    let key = up
                        .attributes
                        .get(attribute)
                        .map_or_else(|| "__missing__".to_string(), TopAttrValue::as_partition_key);
                    groups.entry(key).or_default().push(up);
                }
                for (idx, (key, items)) in groups.into_iter().enumerate() {
                    let mut attrs = BTreeMap::new();
                    attrs.insert("partition_key".into(), TopAttrValue::Str(key));
                    attrs.insert(
                        "partition_size".into(),
                        TopAttrValue::Int(items.len() as i64),
                    );
                    let parent_ids: Vec<WorkItemId> = items.iter().map(|i| i.parent_id).collect();
                    let up_hashes: Vec<MerkleHash> =
                        items.iter().map(|i| i.upstream_hash).collect();
                    let input_hash = compute_item_input_hash(&kind, &up_hashes, &attrs);
                    planned.push(WorkItem {
                        id: self.alloc_work_item_id(),
                        node_id,
                        index: idx,
                        parent_ids,
                        attributes: attrs,
                        input_hash,
                        output_hash: None,
                        state: WorkItemState::Dirty,
                        payload: None,
                        dynamic_outputs: Vec::new(),
                    });
                }
            }
            TopNodeKind::DynamicPartition {
                group_size,
                ref key_attr,
            } => {
                let gsize = group_size.max(1);
                let mut buckets: BTreeMap<String, Vec<&ExpandedUpstreamItem>> = BTreeMap::new();
                for up in upstream {
                    let key = key_attr
                        .as_ref()
                        .and_then(|k| up.attributes.get(k))
                        .map_or_else(|| "all".to_string(), TopAttrValue::as_partition_key);
                    buckets.entry(key).or_default().push(up);
                }
                let mut idx = 0_usize;
                for (key, items) in buckets {
                    for chunk in items.chunks(gsize) {
                        let mut attrs = BTreeMap::new();
                        attrs.insert("dynamic_key".into(), TopAttrValue::Str(key.clone()));
                        attrs.insert(
                            "partition_size".into(),
                            TopAttrValue::Int(chunk.len() as i64),
                        );
                        let parent_ids: Vec<WorkItemId> =
                            chunk.iter().map(|i| i.parent_id).collect();
                        let up_hashes: Vec<MerkleHash> =
                            chunk.iter().map(|i| i.upstream_hash).collect();
                        let input_hash = compute_item_input_hash(&kind, &up_hashes, &attrs);
                        planned.push(WorkItem {
                            id: self.alloc_work_item_id(),
                            node_id,
                            index: idx,
                            parent_ids,
                            attributes: attrs,
                            input_hash,
                            output_hash: None,
                            state: WorkItemState::Dirty,
                            payload: None,
                            dynamic_outputs: Vec::new(),
                        });
                        idx += 1;
                    }
                }
            }
            TopNodeKind::PackFpck { ref archive_name } => {
                let mut attrs = BTreeMap::new();
                attrs.insert("archive".into(), TopAttrValue::Str(archive_name.clone()));
                attrs.insert(
                    "packed_item_count".into(),
                    TopAttrValue::Int(upstream.len() as i64),
                );
                let parent_ids: Vec<WorkItemId> = upstream.iter().map(|i| i.parent_id).collect();
                let up_hashes: Vec<MerkleHash> = upstream.iter().map(|i| i.upstream_hash).collect();
                let input_hash = compute_item_input_hash(&kind, &up_hashes, &attrs);
                planned.push(WorkItem {
                    id: self.alloc_work_item_id(),
                    node_id,
                    index: 0,
                    parent_ids,
                    attributes: attrs,
                    input_hash,
                    output_hash: None,
                    state: WorkItemState::Dirty,
                    payload: None,
                    dynamic_outputs: Vec::new(),
                });
            }
            TopNodeKind::AttributeCreate {
                ref name,
                ref value,
            } => {
                if upstream.is_empty() {
                    let mut attrs = BTreeMap::new();
                    attrs.insert(name.clone(), value.clone());
                    let input_hash = compute_item_input_hash(&kind, &[], &attrs);
                    planned.push(WorkItem {
                        id: self.alloc_work_item_id(),
                        node_id,
                        index: 0,
                        parent_ids: Vec::new(),
                        attributes: attrs,
                        input_hash,
                        output_hash: None,
                        state: WorkItemState::Dirty,
                        payload: None,
                        dynamic_outputs: Vec::new(),
                    });
                } else {
                    for (idx, up) in upstream.iter().enumerate() {
                        let mut attrs = up.attributes.clone();
                        attrs.insert(name.clone(), value.clone());
                        let input_hash =
                            compute_item_input_hash(&kind, &[up.upstream_hash], &attrs);
                        planned.push(WorkItem {
                            id: self.alloc_work_item_id(),
                            node_id,
                            index: idx,
                            parent_ids: vec![up.parent_id],
                            attributes: attrs,
                            input_hash,
                            output_hash: None,
                            state: WorkItemState::Dirty,
                            payload: None,
                            dynamic_outputs: Vec::new(),
                        });
                    }
                }
            }
            TopNodeKind::SopCook { .. }
            | TopNodeKind::CopBake { .. }
            | TopNodeKind::MlDistill { .. } => {
                if upstream.is_empty() {
                    let mut attrs = BTreeMap::new();
                    attrs.insert("node_hash".into(), TopAttrValue::Str(node_hash.to_hex()));
                    let input_hash = compute_item_input_hash(&kind, &[], &attrs);
                    planned.push(WorkItem {
                        id: self.alloc_work_item_id(),
                        node_id,
                        index: 0,
                        parent_ids: Vec::new(),
                        attributes: attrs,
                        input_hash,
                        output_hash: None,
                        state: WorkItemState::Dirty,
                        payload: None,
                        dynamic_outputs: Vec::new(),
                    });
                } else {
                    for (idx, up) in upstream.iter().enumerate() {
                        let attrs = up.attributes.clone();
                        let input_hash =
                            compute_item_input_hash(&kind, &[up.upstream_hash], &attrs);
                        planned.push(WorkItem {
                            id: self.alloc_work_item_id(),
                            node_id,
                            index: idx,
                            parent_ids: vec![up.parent_id],
                            attributes: attrs,
                            input_hash,
                            output_hash: None,
                            state: WorkItemState::Dirty,
                            payload: None,
                            dynamic_outputs: Vec::new(),
                        });
                    }
                }
            }
        }

        planned
    }
}

struct ExpandedUpstreamItem {
    parent_id: WorkItemId,
    attributes: BTreeMap<String, TopAttrValue>,
    upstream_hash: MerkleHash,
}

fn compute_item_input_hash(
    kind: &TopNodeKind,
    upstream_hashes: &[MerkleHash],
    attributes: &BTreeMap<String, TopAttrValue>,
) -> MerkleHash {
    let mut h = MerkleHasher::new(b"top-item-in-v1");
    match kind {
        TopNodeKind::Wedge { attribute, .. } => {
            // Only fold the wedge attribute name; this item's specific value is in `attributes`
            // so editing one seed does not dirty sibling wedge items.
            h.write_u8(10);
            h.write_str(attribute);
        }
        other => other.hash_into(&mut h),
    }
    h.write_u64(upstream_hashes.len() as u64);
    for &uh in upstream_hashes {
        h.write_hash(uh);
    }
    hash_attr_map(attributes, &mut h);
    h.finish()
}

fn hash_bytes_le(hash: MerkleHash) -> [u8; 32] {
    let mut bytes = [0; 32];
    for (word, slot) in hash.0.into_iter().zip(bytes.chunks_exact_mut(8)) {
        slot.copy_from_slice(&word.to_le_bytes());
    }
    bytes
}

fn checkpoint_read_hash(bytes: &[u8]) -> MerkleHash {
    MerkleHash(std::array::from_fn(|i| {
        u64::from_le_bytes(bytes[i * 8..(i + 1) * 8].try_into().unwrap())
    }))
}

fn work_output_hash(payload: MerkleHash, dynamic_outputs: &[TopWorkOutput]) -> MerkleHash {
    let mut hash = MerkleHasher::new(b"top-output-v1");
    hash.write_hash(payload);
    for output in dynamic_outputs {
        hash.write_hash(output.payload.digest);
    }
    hash.finish()
}

fn builtin_work_digest<'a>(
    kind: &TopNodeKind,
    item: &WorkItem,
    parents: impl Iterator<Item = &'a WorkItem>,
) -> MerkleHash {
    let mut hash = MerkleHasher::new(b"top-builtin-cook");
    kind.hash_into(&mut hash);
    hash.write_hash(item.input_hash);
    for parent in parents {
        hash.write_hash(parent.output_hash.unwrap_or(parent.input_hash));
    }
    hash.finish()
}

fn builtin_work_payload(item: &WorkItem, digest: MerkleHash) -> TopWorkPayload {
    TopWorkPayload {
        digest,
        bytes: hash_bytes_le(digest).to_vec(),
        tags: item.attributes.clone(),
    }
}

fn execute_work_item(
    kind: &TopNodeKind,
    item: &WorkItem,
    parents: &[&WorkItem],
    custom: Option<&TopCookHandler>,
) -> Result<(TopWorkPayload, Vec<TopWorkOutput>), String> {
    if let Some(handler) = custom {
        let dyn_outputs = handler(kind, item, parents)?;
        let mut h = MerkleHasher::new(b"top-custom-payload");
        h.write_hash(item.input_hash);
        let mut combined_bytes = Vec::new();
        for d in &dyn_outputs {
            h.write_hash(d.payload.digest);
            combined_bytes.extend_from_slice(&d.payload.bytes);
        }
        return Ok((
            TopWorkPayload {
                digest: h.finish(),
                bytes: combined_bytes,
                tags: item.attributes.clone(),
            },
            dyn_outputs,
        ));
    }

    let digest = builtin_work_digest(kind, item, parents.iter().copied());
    Ok((builtin_work_payload(item, digest), Vec::new()))
}

// ============================================================================
// 5. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn checkpoint_restarts_completed_builtins_and_recooks_custom_products() {
        fn fixture(count: i64, interrupt: bool) -> (TopScheduler, [TopNodeId; 3]) {
            let mut scheduler = TopScheduler::new();
            let wedge = scheduler.add_node(
                "Grass seed wedge",
                TopNodeKind::Wedge {
                    attribute: "seed".into(),
                    values: (0..count).map(TopAttrValue::Int).collect(),
                },
            );
            let bake = scheduler.add_node(
                "Recipe evaluator",
                TopNodeKind::SopCook {
                    op_name: "fixture".into(),
                    params: BTreeMap::new(),
                },
            );
            let pack = scheduler.add_node(
                "Pack output",
                TopNodeKind::PackFpck {
                    archive_name: "flora.fpck".into(),
                },
            );
            scheduler.add_edge(wedge, bake).unwrap();
            scheduler.add_edge(bake, pack).unwrap();
            scheduler
                .set_custom_handler(
                    bake,
                    Arc::new(move |_, item, _| {
                        if interrupt && item.index == 0 {
                            return Err("stopped before publish".into());
                        }
                        Ok(vec![TopWorkOutput {
                            attributes: item.attributes.clone(),
                            payload: TopWorkPayload {
                                digest: item.input_hash,
                                bytes: vec![item.index as u8],
                                tags: item.attributes.clone(),
                            },
                        }])
                    }),
                )
                .unwrap();
            (scheduler, [wedge, bake, pack])
        }

        let (mut interrupted, _) = fixture(60, true);
        assert!(matches!(
            interrupted.cook_all(4),
            Err(TopError::CookFailed(_))
        ));
        let checkpoint = interrupted.export_cook_checkpoint().unwrap();

        let (mut resumed, nodes) = fixture(60, false);
        assert_eq!(resumed.import_cook_checkpoint(&checkpoint).unwrap(), 60);
        let resumed_stats = resumed.cook_all(2).unwrap();
        assert_eq!(resumed_stats.items_cached, 60);
        // Even the built-in pack consumes outputs from an unattested handler.
        assert_eq!(resumed_stats.items_cooked, 61);
        assert_eq!(resumed.export_cook_checkpoint().unwrap(), checkpoint);

        let (mut cold, _) = fixture(60, false);
        assert_eq!(cold.cook_all(1).unwrap().items_cooked, 121);
        for node in nodes {
            assert_eq!(resumed.node_work_items(node), cold.node_work_items(node));
        }

        let (mut changed, _) = fixture(59, false);
        assert!(matches!(
            changed.import_cook_checkpoint(&checkpoint),
            Err(TopError::InvalidCheckpoint(
                "graph differs from the checkpoint"
            ))
        ));
        assert_eq!(changed.cook_all(1).unwrap().items_cached, 0);

        let (mut repaired, _) = fixture(60, false);
        let mut damaged = checkpoint;
        *damaged.last_mut().unwrap() ^= 1;
        assert!(
            repaired
                .import_cook_checkpoint(&damaged[..damaged.len() - 1])
                .is_err()
        );
        repaired.import_cook_checkpoint(&damaged).unwrap();
        let repaired_stats = repaired.cook_all(2).unwrap();
        assert_eq!(repaired_stats.items_cached, 59);
        assert_eq!(repaired_stats.items_cooked, 62);
        for node in nodes {
            assert_eq!(repaired.node_work_items(node), cold.node_work_items(node));
        }
    }

    #[test]
    fn cycle_detection_rejects_self_loops_and_cycles() {
        let mut sched = TopScheduler::new();
        let a = sched.add_node(
            "WedgeA",
            TopNodeKind::Wedge {
                attribute: "seed".into(),
                values: vec![TopAttrValue::Int(1)],
            },
        );
        let b = sched.add_node(
            "SopB",
            TopNodeKind::SopCook {
                op_name: "rock_forge".into(),
                params: BTreeMap::new(),
            },
        );
        let c = sched.add_node(
            "PackC",
            TopNodeKind::PackFpck {
                archive_name: "out.fpck".into(),
            },
        );

        assert_eq!(sched.add_edge(a, a), Err(TopError::CycleDetected(a)));
        sched.add_edge(a, b).unwrap();
        sched.add_edge(b, c).unwrap();
        assert!(matches!(
            sched.add_edge(c, a),
            Err(TopError::CycleDetected(_))
        ));
        assert!(sched.topological_order().is_ok());
    }

    #[test]
    fn selective_downstream_dirtying_only_recooks_affected_seed_and_branch() {
        let mut sched = TopScheduler::new();
        let branch_a_wedge = sched.add_node(
            "SeedWedgeA",
            TopNodeKind::Wedge {
                attribute: "seed".into(),
                values: vec![
                    TopAttrValue::Int(10),
                    TopAttrValue::Int(20),
                    TopAttrValue::Int(30),
                ],
            },
        );
        let branch_a_sop = sched.add_node(
            "RockA",
            TopNodeKind::SopCook {
                op_name: "rock".into(),
                params: BTreeMap::new(),
            },
        );

        let branch_b_attr = sched.add_node(
            "AttrB",
            TopNodeKind::AttributeCreate {
                name: "biome".into(),
                value: TopAttrValue::Str("alpine".into()),
            },
        );
        let branch_b_cop = sched.add_node(
            "CopB",
            TopNodeKind::CopBake {
                channel_name: "albedo".into(),
                resolution: [512, 512],
                params: BTreeMap::new(),
            },
        );

        let a_counter = Arc::new(AtomicUsize::new(0));
        let b_counter = Arc::new(AtomicUsize::new(0));

        let a_cnt_c = Arc::clone(&a_counter);
        sched
            .set_custom_handler(
                branch_a_sop,
                Arc::new(move |_kind, item, _parents| {
                    a_cnt_c.fetch_add(1, Ordering::Relaxed);
                    Ok(vec![TopWorkOutput {
                        attributes: item.attributes.clone(),
                        payload: TopWorkPayload {
                            digest: item.input_hash,
                            bytes: vec![1],
                            tags: BTreeMap::new(),
                        },
                    }])
                }),
            )
            .unwrap();

        let b_cnt_c = Arc::clone(&b_counter);
        sched
            .set_custom_handler(
                branch_b_cop,
                Arc::new(move |_kind, item, _parents| {
                    b_cnt_c.fetch_add(1, Ordering::Relaxed);
                    Ok(vec![TopWorkOutput {
                        attributes: item.attributes.clone(),
                        payload: TopWorkPayload {
                            digest: item.input_hash,
                            bytes: vec![2],
                            tags: BTreeMap::new(),
                        },
                    }])
                }),
            )
            .unwrap();

        sched.add_edge(branch_a_wedge, branch_a_sop).unwrap();
        sched.add_edge(branch_b_attr, branch_b_cop).unwrap();

        let stats1 = sched.cook_all(4).unwrap();
        assert_eq!(a_counter.load(Ordering::Relaxed), 3);
        assert_eq!(b_counter.load(Ordering::Relaxed), 1);
        assert_eq!(stats1.items_cached, 0);

        // Mutate ONLY 1 seed inside branch_a_wedge (20 -> 99); branch B AND seeds 10, 30 must stay cached!
        sched
            .set_node_kind(
                branch_a_wedge,
                TopNodeKind::Wedge {
                    attribute: "seed".into(),
                    values: vec![
                        TopAttrValue::Int(10),
                        TopAttrValue::Int(99),
                        TopAttrValue::Int(30),
                    ],
                },
            )
            .unwrap();

        let stats2 = sched.cook_all(4).unwrap();
        // Only 1 new seed item executed in branch A; 0 executed in branch B!
        assert_eq!(a_counter.load(Ordering::Relaxed), 4);
        assert_eq!(b_counter.load(Ordering::Relaxed), 1);
        assert!(stats2.items_cached >= 3);
    }

    #[test]
    fn dynamic_partitioning_and_bounded_offthread_workers() {
        let mut sched = TopScheduler::new();
        let wedge = sched.add_node(
            "TileWedge",
            TopNodeKind::Wedge {
                attribute: "tile".into(),
                values: vec![TopAttrValue::Int(0), TopAttrValue::Int(1)],
            },
        );
        let fanout_sop = sched.add_node(
            "ScatterRocks",
            TopNodeKind::SopCook {
                op_name: "scatter".into(),
                params: BTreeMap::new(),
            },
        );
        let dyn_part = sched.add_node(
            "DynamicBatches",
            TopNodeKind::DynamicPartition {
                group_size: 3,
                key_attr: None,
            },
        );
        let pack = sched.add_node(
            "PackArchive",
            TopNodeKind::PackFpck {
                archive_name: "rocks.fpck".into(),
            },
        );

        let thread_ids = Arc::new(std::sync::Mutex::new(HashSet::new()));
        let tid_ref = Arc::clone(&thread_ids);
        // Tile 0 emits 2 rocks, Tile 1 emits 5 rocks -> 7 total dynamic outputs!
        sched
            .set_custom_handler(
                fanout_sop,
                Arc::new(move |_kind, item, _parents| {
                    tid_ref.lock().unwrap().insert(std::thread::current().id());
                    let tile = match item.attributes.get("tile") {
                        Some(TopAttrValue::Int(t)) => *t,
                        _ => 0,
                    };
                    let count = if tile == 0 { 2 } else { 5 };
                    let mut outs = Vec::with_capacity(count);
                    for i in 0..count {
                        let mut attrs = BTreeMap::new();
                        attrs.insert("rock_id".into(), TopAttrValue::Int(tile * 100 + i as i64));
                        outs.push(TopWorkOutput {
                            attributes: attrs,
                            payload: TopWorkPayload {
                                digest: item.input_hash,
                                bytes: vec![tile as u8, i as u8],
                                tags: BTreeMap::new(),
                            },
                        });
                    }
                    Ok(outs)
                }),
            )
            .unwrap();

        sched.add_edge(wedge, fanout_sop).unwrap();
        sched.add_edge(fanout_sop, dyn_part).unwrap();
        sched.add_edge(dyn_part, pack).unwrap();

        let stats = sched.cook_all(2).unwrap();
        assert_eq!(stats.dynamic_items_emitted, 7);
        // 7 items partitioned by group_size=3 -> 3 partition items (3, 3, 1)
        let part_items = sched.node_work_items(dyn_part);
        assert_eq!(part_items.len(), 3);
        assert_eq!(
            part_items[0].attributes.get("partition_size"),
            Some(&TopAttrValue::Int(3))
        );
        assert_eq!(
            part_items[2].attributes.get("partition_size"),
            Some(&TopAttrValue::Int(1))
        );
        // Executed on off-thread workers (distinct from main test thread)
        let main_tid = std::thread::current().id();
        let used = thread_ids.lock().unwrap();
        assert!(!used.contains(&main_tid));
        assert!(used.len() <= 2);

        let pack_items = sched.node_work_items(pack);
        assert_eq!(pack_items.len(), 1);
        assert_eq!(
            pack_items[0].attributes.get("packed_item_count"),
            Some(&TopAttrValue::Int(3))
        );
    }
}
