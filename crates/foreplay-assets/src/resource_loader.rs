//! Clean-room `MPL-2.0` Multi-Threaded `ResourceLoader`, Cycle-Safe Dependency DAG,
//! and Deterministic Byte-Budget Streaming (`foreplay-assets`).
//!
//! `Mirrors ResourceLoader (core/io/resource_loader.cpp)` and
//! `Mirrors ResourceUID (core/io/resource_uid.cpp)` while improving upon Godot's
//! architecture with:
//! - Bounded worker-pool scheduling with strict 4-tier priority queues
//!   (`LoadPriority::{Critical, High, Normal, Background}`) and transitive
//!   priority inheritance (preventing priority inversion).
//! - Lock-free-of-blocking two-stage DAG execution (`parse_stage` -> cycle check
//!   & child dispatch -> `finalize_stage`), eliminating worker-pool starvation
//!   deadlocks even with `worker_threads = 1` on deep diamond graphs.
//! - Canonical `res://` / `uid://` deduplication returning shared in-flight
//!   `ResourceLoadHandle`s that implement both `Condvar`-backed blocking wait
//!   and `std::future::Future`.
//! - Explicit cycle rejection reporting the exact closed cycle path
//!   (`a -> b -> ... -> a`), including concurrent multi-threaded cycle races.
//! - Exact dual reference counting (`external_refs` via RAII [`ResourceGuard`] +
//!   sub-resource DAG `dependents`) with cascading deterministic LRU/priority
//!   eviction under [`ResidencyBudget`].
//! - Content-hash (64-bit FNV-1a) hot-reload change detection and transitive
//!   dependent refresh with atomic generation swaps.

use crate::bvh::{BvhClip, parse_bvh};
use crate::glb::{LoadedGlbAsset, load_glb_or_gltf_bytes};
use crate::mod_vfs::{ModOverlayVfs, normalize_res_path};
use foreplay_ir::{IrScene, IrValue};
use serde::{Deserialize, Serialize};
use std::any::Any;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, VecDeque};
use std::fmt;
use std::future::Future;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::task::{Context, Poll, Waker};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use thiserror::Error;

const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0100_0000_01b3;

/// Computes a deterministic 64-bit FNV-1a content hash for raw bytes.
#[must_use]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = FNV1A_OFFSET_BASIS;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn read_unpoisoned<T>(lock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    lock.read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn write_unpoisoned<T>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    lock.write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

// ============================================================================
// Canonical Resource UID & Registry (`Mirrors ResourceUID (core/io/resource_uid.cpp)`)
// ============================================================================

/// Stable 64-bit resource unique identifier (`uid://<16-hex>`).
///
/// `Mirrors ResourceUID::ID (core/io/resource_uid.h)`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct ResourceUid(pub u64);

impl ResourceUid {
    /// Deterministically derives a [`ResourceUid`] from a canonical `res://` path using FNV-1a.
    #[must_use]
    pub fn from_path_fnv1a(canonical_path: &str) -> Self {
        Self(fnv1a_64(canonical_path.as_bytes()))
    }

    /// Parses a `uid://<hex>` URI into a [`ResourceUid`].
    pub fn parse_uri(uri: &str) -> Result<Self, ResourceLoadError> {
        let trimmed = uri.trim();
        let hex = trimmed
            .strip_prefix("uid://")
            .ok_or_else(|| ResourceLoadError::InvalidPath(uri.to_owned()))?;
        if hex.is_empty() {
            return Err(ResourceLoadError::InvalidPath(uri.to_owned()));
        }
        u64::from_str_radix(hex, 16)
            .map(Self)
            .map_err(|_| ResourceLoadError::InvalidPath(uri.to_owned()))
    }

    /// Formats this UID as a canonical `uid://<16-lowercase-hex>` string.
    #[must_use]
    pub fn to_uri(self) -> String {
        format!("uid://{:016x}", self.0)
    }

    /// Returns the raw 64-bit integer value.
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

impl fmt::Display for ResourceUid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "uid://{:016x}", self.0)
    }
}

/// Bidirectional `uid://` <-> canonical `res://` registry.
///
/// `Mirrors ResourceUID (core/io/resource_uid.cpp)`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceUidRegistry {
    uid_to_path: BTreeMap<String, String>,
    path_to_uid: BTreeMap<String, String>,
}

impl ResourceUidRegistry {
    /// Creates an empty UID registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a bidirectional mapping between a `uid://` URI and a canonical `res://` path.
    pub fn register(
        &mut self,
        uid_uri: &str,
        res_path: &str,
    ) -> Result<(String, String), ResourceLoadError> {
        let uid = uid_uri.trim();
        if !uid.starts_with("uid://") || uid.len() <= "uid://".len() {
            return Err(ResourceLoadError::InvalidPath(uid_uri.to_owned()));
        }
        let canonical_path = normalize_res_path(res_path)
            .map_err(|_| ResourceLoadError::InvalidPath(res_path.to_owned()))?;
        let canonical_uid = uid.to_owned();

        if let Some(old_uid) = self.path_to_uid.remove(&canonical_path) {
            self.uid_to_path.remove(&old_uid);
        }
        if let Some(old_path) = self.uid_to_path.remove(&canonical_uid) {
            self.path_to_uid.remove(&old_path);
        }

        self.path_to_uid
            .insert(canonical_path.clone(), canonical_uid.clone());
        self.uid_to_path
            .insert(canonical_uid.clone(), canonical_path.clone());
        Ok((canonical_uid, canonical_path))
    }

    /// Returns the registered UID URI for `res_path`, or derives and registers a deterministic
    /// FNV-1a `uid://` URI if none is registered yet.
    pub fn ensure_uid(&mut self, res_path: &str) -> Result<String, ResourceLoadError> {
        let canonical_path = normalize_res_path(res_path)
            .map_err(|_| ResourceLoadError::InvalidPath(res_path.to_owned()))?;
        if let Some(existing) = self.path_to_uid.get(&canonical_path) {
            return Ok(existing.clone());
        }
        let uid = ResourceUid::from_path_fnv1a(&canonical_path).to_uri();
        self.register(&uid, &canonical_path)?;
        Ok(uid)
    }

    /// Resolves a `uid://` URI to its canonical `res://` path.
    #[must_use]
    pub fn resolve_path(&self, uid_uri: &str) -> Option<&str> {
        self.uid_to_path.get(uid_uri.trim()).map(String::as_str)
    }

    /// Resolves a `res://` path to its registered `uid://` URI.
    #[must_use]
    pub fn get_uid(&self, res_path: &str) -> Option<&str> {
        let canonical = normalize_res_path(res_path).ok()?;
        self.path_to_uid.get(&canonical).map(String::as_str)
    }

    /// Removes the mapping associated with `res_path`.
    pub fn remove_path(&mut self, res_path: &str) -> Option<String> {
        let canonical = normalize_res_path(res_path).ok()?;
        let uid = self.path_to_uid.remove(&canonical)?;
        self.uid_to_path.remove(&uid);
        Some(uid)
    }

    /// Removes the mapping associated with `uid_uri`.
    pub fn remove_uid(&mut self, uid_uri: &str) -> Option<String> {
        let path = self.uid_to_path.remove(uid_uri.trim())?;
        self.path_to_uid.remove(&path);
        Some(path)
    }

    /// Number of registered bidirectional mappings.
    #[must_use]
    pub fn len(&self) -> usize {
        self.uid_to_path.len()
    }

    /// Returns `true` when no mappings are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.uid_to_path.is_empty()
    }

    /// Loads entries from Godot 4's `.godot/uid_cache.txt` (`res://path:::uid://id`) format.
    pub fn load_cache_text(&mut self, text: &str) -> Result<usize, ResourceLoadError> {
        let mut count = 0usize;
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with(';') {
                continue;
            }
            if let Some((path, uid)) = trimmed.split_once(":::") {
                self.register(uid.trim(), path.trim())?;
                count += 1;
            } else if let Some((first, second)) = trimmed.split_once(char::is_whitespace) {
                let first = first.trim();
                let second = second.trim();
                if first.starts_with("uid://") {
                    self.register(first, second)?;
                    count += 1;
                } else if second.starts_with("uid://") {
                    self.register(second, first)?;
                    count += 1;
                }
            }
        }
        Ok(count)
    }

    /// Serializes mappings in deterministic sorted `res://path:::uid://id` text format.
    #[must_use]
    pub fn save_cache_text(&self) -> String {
        let mut out = String::new();
        for (path, uid) in &self.path_to_uid {
            out.push_str(path);
            out.push_str(":::");
            out.push_str(uid);
            out.push('\n');
        }
        out
    }

    fn resolve_canonical(
        &self,
        path_or_uid: &str,
    ) -> Result<(String, ResourceUid), ResourceLoadError> {
        let trimmed = path_or_uid.trim();
        if trimmed.starts_with("uid://") {
            let canonical_path = self
                .uid_to_path
                .get(trimmed)
                .ok_or_else(|| ResourceLoadError::UnresolvedUid(trimmed.to_owned()))?
                .clone();
            let uid = ResourceUid::parse_uri(trimmed)
                .unwrap_or_else(|_| ResourceUid::from_path_fnv1a(&canonical_path));
            Ok((canonical_path, uid))
        } else {
            let canonical_path = normalize_res_path(trimmed)
                .map_err(|_| ResourceLoadError::InvalidPath(path_or_uid.to_owned()))?;
            let uid = self
                .path_to_uid
                .get(&canonical_path)
                .and_then(|u| ResourceUid::parse_uri(u).ok())
                .unwrap_or_else(|| ResourceUid::from_path_fnv1a(&canonical_path));
            Ok((canonical_path, uid))
        }
    }
}

// ============================================================================
// Priority, Status, Residency Budget & Errors
// ============================================================================

/// Four-tier priority scheduling class for threaded resource streaming.
///
/// Higher tiers (`Critical > High > Normal > Background`) preempt lower tiers in
/// the worker pool queue and propagate transitively to pending dependencies.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum LoadPriority {
    Background = 0,
    #[default]
    Normal = 1,
    High = 2,
    Critical = 3,
}

/// Asynchronous load state reported by [`ResourceLoader::load_threaded_get_status`].
///
/// `Mirrors ResourceLoader::ThreadLoadStatus (core/io/resource_loader.h)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ThreadLoadStatus {
    /// Resource has not been requested, cannot be resolved, or was evicted from cache.
    InvalidResource,
    /// Resource (or one of its dependencies) is currently queued or loading on a worker thread.
    InProgress,
    /// Resource loading failed due to I/O, decode error, missing dependency, or cycle.
    Failed,
    /// Resource and its dependency DAG are completely loaded (`progress == 1.0`).
    Loaded(f32),
}

impl ThreadLoadStatus {
    /// Returns `true` if the resource is loaded and resident.
    #[must_use]
    pub const fn is_loaded(self) -> bool {
        matches!(self, Self::Loaded(_))
    }

    /// Returns `true` if the resource is currently loading.
    #[must_use]
    pub const fn is_in_progress(self) -> bool {
        matches!(self, Self::InProgress)
    }

    /// Returns `true` if the resource failed to load.
    #[must_use]
    pub const fn is_failed(self) -> bool {
        matches!(self, Self::Failed)
    }

    /// Returns `true` if the resource is unknown/evicted.
    #[must_use]
    pub const fn is_invalid(self) -> bool {
        matches!(self, Self::InvalidResource)
    }
}

/// Deterministic eviction ordering policy applied under [`ResidencyBudget`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum EvictionPolicy {
    /// Evict lowest [`LoadPriority`] first (`Background` -> `Normal` -> `High` -> `Critical`),
    /// breaking ties by oldest monotonic LRU access sequence, then canonical path.
    #[default]
    PriorityThenLru,
    /// Evict oldest monotonic LRU access sequence first regardless of priority,
    /// breaking ties by lowest [`LoadPriority`], then canonical path.
    StrictLru,
}

/// Configurable byte budget governing resident cache size and deterministic eviction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidencyBudget {
    /// Maximum target resident bytes.
    pub max_bytes: usize,
    /// High-water threshold that triggers eviction (clamped to `<= max_bytes`).
    pub high_water_bytes: usize,
    /// Target byte footprint to evict down to once `high_water_bytes` is exceeded.
    pub low_water_bytes: usize,
    /// Victim ordering policy (`PriorityThenLru` or `StrictLru`).
    pub policy: EvictionPolicy,
    /// Whether unreferenced `LoadPriority::Critical` resources may be evicted under pressure.
    pub evict_critical: bool,
}

impl Default for ResidencyBudget {
    fn default() -> Self {
        Self::unlimited()
    }
}

impl ResidencyBudget {
    /// Creates an unbounded residency budget (no automatic byte-pressure eviction).
    #[must_use]
    pub const fn unlimited() -> Self {
        Self {
            max_bytes: usize::MAX,
            high_water_bytes: usize::MAX,
            low_water_bytes: usize::MAX,
            policy: EvictionPolicy::PriorityThenLru,
            evict_critical: true,
        }
    }

    /// Creates a deterministic byte budget with `high_water = low_water = max_bytes`.
    #[must_use]
    pub const fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            high_water_bytes: max_bytes,
            low_water_bytes: max_bytes,
            policy: EvictionPolicy::PriorityThenLru,
            evict_critical: true,
        }
    }

    /// Creates a watermark budget that triggers eviction above `high_water_bytes` and
    /// reclaims down to `low_water_bytes`.
    #[must_use]
    pub fn with_watermarks(
        max_bytes: usize,
        high_water_bytes: usize,
        low_water_bytes: usize,
    ) -> Self {
        let high = high_water_bytes.min(max_bytes);
        let low = low_water_bytes.min(high);
        Self {
            max_bytes,
            high_water_bytes: high,
            low_water_bytes: low,
            policy: EvictionPolicy::PriorityThenLru,
            evict_critical: true,
        }
    }

    /// Configures the eviction victim ordering policy.
    #[must_use]
    pub const fn with_policy(mut self, policy: EvictionPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Configures whether unreferenced [`LoadPriority::Critical`] entries may be evicted.
    #[must_use]
    pub const fn with_evict_critical(mut self, evict_critical: bool) -> Self {
        self.evict_critical = evict_critical;
        self
    }
}

/// Startup configuration for [`ResourceLoader`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceLoaderConfig {
    /// Number of background worker threads (minimum 1).
    pub worker_threads: usize,
    /// Resident memory budget and eviction policy.
    pub budget: ResidencyBudget,
    /// Default priority used by convenience helpers.
    pub default_priority: LoadPriority,
}

impl Default for ResourceLoaderConfig {
    fn default() -> Self {
        let default_workers = thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(4)
            .clamp(2, 8);
        Self {
            worker_threads: default_workers,
            budget: ResidencyBudget::unlimited(),
            default_priority: LoadPriority::Normal,
        }
    }
}

/// Errors produced by [`ResourceLoader`], [`ResourceUidRegistry`], and [`DependencyDag`].
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ResourceLoadError {
    #[error("invalid resource path or URI: `{0}`")]
    InvalidPath(String),
    #[error("unresolved resource UID: `{0}`")]
    UnresolvedUid(String),
    #[error("resource not found: `{0}`")]
    NotFound(String),
    #[error("resource was not requested or was evicted: `{0}`")]
    NotRequested(String),
    #[error("failed to decode resource `{path}`: {message}")]
    DecodeError { path: String, message: String },
    #[error("dependency cycle detected: {}", format_cycle_path(.cycle))]
    DependencyCycle { cycle: Vec<String> },
    #[error("dependency `{dependency}` of `{path}` failed to load: {reason}")]
    DependencyFailed {
        path: String,
        dependency: String,
        reason: String,
    },
    #[error(
        "cannot unload `{path}` while in use (external_refs={external_refs}, dependents={dependents})"
    )]
    ResourceInUse {
        path: String,
        external_refs: usize,
        dependents: usize,
    },
    #[error("timed out waiting for resource `{0}`")]
    Timeout(String),
    #[error("resource loader has shut down")]
    LoaderShutDown,
    #[error("I/O error reading `{path}`: {message}")]
    Io { path: String, message: String },
}

fn decode_err(path: &str, err: impl fmt::Display) -> ResourceLoadError {
    ResourceLoadError::DecodeError {
        path: path.to_owned(),
        message: err.to_string(),
    }
}

fn format_cycle_path(cycle: &[String]) -> String {
    cycle.join(" -> ")
}

// ============================================================================
// Payloads, Loaded Resource Views & RAII `ResourceGuard`
// ============================================================================

/// Zero-copy shared payload container for resources managed by [`ResourceLoader`].
#[derive(Clone)]
pub enum ResourcePayload {
    /// Parsed canonical Foreplay scene (`.fscn`).
    Scene(Arc<IrScene>),
    /// Decoded glTF 2.0 / `.glb` rigged mesh, skeleton, materials, and animations.
    Glb(Arc<LoadedGlbAsset>),
    /// Decoded `.bvh` motion-capture skeleton and animation clip.
    Bvh(Arc<BvhClip>),
    /// Arbitrary immutable binary asset payload.
    Bytes(Arc<[u8]>),
    /// UTF-8 text payload (e.g., scripts, shaders, configs).
    Text(Arc<str>),
    /// Parsed structured JSON manifest or data resource.
    Json(Arc<serde_json::Value>),
    /// Extensible typed payload produced by a custom [`ResourceFormatLoader`].
    Custom {
        type_name: &'static str,
        value: Arc<dyn Any + Send + Sync>,
    },
}

impl fmt::Debug for ResourcePayload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scene(s) => f
                .debug_struct("ResourcePayload::Scene")
                .field("name", &s.name)
                .field("nodes", &s.nodes.len())
                .finish(),
            Self::Glb(g) => f
                .debug_struct("ResourcePayload::Glb")
                .field("meshes", &g.meshes.len())
                .field("nodes", &g.nodes.len())
                .finish(),
            Self::Bvh(b) => f
                .debug_struct("ResourcePayload::Bvh")
                .field("joints", &b.joints.len())
                .field("frames", &b.frames.len())
                .finish(),
            Self::Bytes(b) => f
                .debug_struct("ResourcePayload::Bytes")
                .field("len", &b.len())
                .finish(),
            Self::Text(t) => f
                .debug_struct("ResourcePayload::Text")
                .field("len", &t.len())
                .finish(),
            Self::Json(j) => f.debug_tuple("ResourcePayload::Json").field(j).finish(),
            Self::Custom { type_name, .. } => f
                .debug_struct("ResourcePayload::Custom")
                .field("type_name", type_name)
                .finish(),
        }
    }
}

impl ResourcePayload {
    /// Wraps any `Send + Sync + 'static` custom value as a [`ResourcePayload::Custom`].
    #[must_use]
    pub fn custom<T: Any + Send + Sync>(value: T) -> Self {
        Self::Custom {
            type_name: std::any::type_name::<T>(),
            value: Arc::new(value),
        }
    }

    /// Returns the parsed [`IrScene`] if this payload is a scene.
    #[must_use]
    pub fn as_scene(&self) -> Option<&IrScene> {
        match self {
            Self::Scene(s) => Some(s.as_ref()),
            _ => None,
        }
    }

    /// Returns the decoded [`LoadedGlbAsset`] if this payload is a `.glb`/`.gltf`.
    #[must_use]
    pub fn as_glb(&self) -> Option<&LoadedGlbAsset> {
        match self {
            Self::Glb(g) => Some(g.as_ref()),
            _ => None,
        }
    }

    /// Returns the decoded [`BvhClip`] if this payload is a `.bvh`.
    #[must_use]
    pub fn as_bvh(&self) -> Option<&BvhClip> {
        match self {
            Self::Bvh(b) => Some(b.as_ref()),
            _ => None,
        }
    }

    /// Returns raw bytes if this payload is [`ResourcePayload::Bytes`].
    #[must_use]
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Bytes(b) => Some(b.as_ref()),
            _ => None,
        }
    }

    /// Returns UTF-8 text if this payload is [`ResourcePayload::Text`].
    #[must_use]
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(t) => Some(t.as_ref()),
            _ => None,
        }
    }

    /// Returns parsed JSON if this payload is [`ResourcePayload::Json`].
    #[must_use]
    pub fn as_json(&self) -> Option<&serde_json::Value> {
        match self {
            Self::Json(j) => Some(j.as_ref()),
            _ => None,
        }
    }

    /// Attempts to downcast a [`ResourcePayload::Custom`] payload to `&T`.
    #[must_use]
    pub fn downcast_ref<T: Any + Send + Sync>(&self) -> Option<&T> {
        match self {
            Self::Custom { value, .. } => value.downcast_ref::<T>(),
            _ => None,
        }
    }
}

/// Immutable metadata + payload snapshot of a loaded resource.
#[derive(Clone, Debug)]
pub struct LoadedResource {
    pub canonical_path: String,
    pub uid: ResourceUid,
    pub type_hint: String,
    pub content_hash: u64,
    pub generation: u64,
    pub resident_bytes: usize,
    pub dependencies: Vec<String>,
    pub payload: ResourcePayload,
}

/// View alias passed to [`ResourceFormatLoader::finalize_stage`] for resolved dependencies.
pub type LoadedResourceView = LoadedResource;

/// RAII reference-counted lease keeping a loaded resource pinned against eviction.
///
/// Cloning increments `external_refs`; dropping decrements `external_refs` and triggers
/// deterministic budget eviction if the cache is currently over its [`ResidencyBudget`].
pub struct ResourceGuard {
    core: Arc<LoaderCore>,
    resource: Arc<LoadedResource>,
    instance_id: u64,
    attached: bool,
}

impl ResourceGuard {
    /// Returns the underlying immutable [`LoadedResource`].
    #[must_use]
    pub fn resource(&self) -> &LoadedResource {
        &self.resource
    }

    /// Returns a cloned `Arc<LoadedResource>` handle (note: detaching from `ResourceGuard`
    /// releases residency pinning once all `ResourceGuard`s are dropped).
    #[must_use]
    pub fn into_arc(self) -> Arc<LoadedResource> {
        self.resource.clone()
    }

    /// Returns `true` if this guard is actively pinning the current resident cache slot.
    #[must_use]
    pub const fn is_resident_attached(&self) -> bool {
        self.attached
    }
}

impl Deref for ResourceGuard {
    type Target = LoadedResource;

    fn deref(&self) -> &Self::Target {
        &self.resource
    }
}

impl Clone for ResourceGuard {
    fn clone(&self) -> Self {
        let attached = if self.attached {
            let mut state = lock_unpoisoned(&self.core.state);
            if let Some(entry) = state.resident.get_mut(&self.resource.canonical_path)
                && entry.instance_id == self.instance_id
            {
                entry.external_refs += 1;
                true
            } else {
                false
            }
        } else {
            false
        };
        Self {
            core: Arc::clone(&self.core),
            resource: Arc::clone(&self.resource),
            instance_id: self.instance_id,
            attached,
        }
    }
}

impl Drop for ResourceGuard {
    fn drop(&mut self) {
        if !self.attached {
            return;
        }
        let mut state = lock_unpoisoned(&self.core.state);
        if let Some(entry) = state.resident.get_mut(&self.resource.canonical_path)
            && entry.instance_id == self.instance_id
        {
            entry.external_refs = entry.external_refs.saturating_sub(1);
            if entry.external_refs == 0 {
                let _ = evict_to_budget_locked(&mut state, None);
            }
        }
    }
}

impl fmt::Debug for ResourceGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResourceGuard")
            .field("canonical_path", &self.resource.canonical_path)
            .field("uid", &self.resource.uid)
            .field("generation", &self.resource.generation)
            .field("resident_bytes", &self.resource.resident_bytes)
            .field("attached", &self.attached)
            .finish()
    }
}

// ============================================================================
// Resource Sources (`Memory`, `ModOverlayVfs`, `Disk`, `Layered`)
// ============================================================================

/// Thread-safe byte & content-hash backing store for [`ResourceLoader`].
pub trait ResourceSource: Send + Sync + fmt::Debug {
    /// Reads the raw bytes for a canonical `res://` path.
    fn read_bytes(&self, canonical_path: &str) -> Result<Vec<u8>, ResourceLoadError>;

    /// Computes a deterministic 64-bit content hash for hot-reload change detection.
    fn content_hash(&self, canonical_path: &str) -> Result<u64, ResourceLoadError> {
        let bytes = self.read_bytes(canonical_path)?;
        Ok(fnv1a_64(&bytes))
    }

    /// Returns `true` if `canonical_path` currently exists in this source.
    fn exists(&self, canonical_path: &str) -> bool {
        self.read_bytes(canonical_path).is_ok()
    }
}

/// Thread-safe in-memory virtual `res://` store supporting live hot-reload mutations.
#[derive(Debug, Default)]
pub struct MemoryResourceSource {
    files: RwLock<BTreeMap<String, Vec<u8>>>,
}

impl MemoryResourceSource {
    /// Creates an empty in-memory resource source.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces bytes at `res_path` (normalized to canonical `res://`).
    pub fn insert(
        &self,
        res_path: &str,
        bytes: impl Into<Vec<u8>>,
    ) -> Result<String, ResourceLoadError> {
        let key = normalize_res_path(res_path)
            .map_err(|_| ResourceLoadError::InvalidPath(res_path.to_owned()))?;
        write_unpoisoned(&self.files).insert(key.clone(), bytes.into());
        Ok(key)
    }

    /// Removes `res_path` from the in-memory store, returning its previous bytes if present.
    pub fn remove(&self, res_path: &str) -> Result<Option<Vec<u8>>, ResourceLoadError> {
        let key = normalize_res_path(res_path)
            .map_err(|_| ResourceLoadError::InvalidPath(res_path.to_owned()))?;
        Ok(write_unpoisoned(&self.files).remove(&key))
    }

    /// Returns `true` if `res_path` exists in memory.
    #[must_use]
    pub fn contains(&self, res_path: &str) -> bool {
        let Ok(key) = normalize_res_path(res_path) else {
            return false;
        };
        read_unpoisoned(&self.files).contains_key(&key)
    }

    /// Lists all canonical paths currently stored.
    #[must_use]
    pub fn list_paths(&self) -> Vec<String> {
        read_unpoisoned(&self.files).keys().cloned().collect()
    }
}

impl ResourceSource for MemoryResourceSource {
    fn read_bytes(&self, canonical_path: &str) -> Result<Vec<u8>, ResourceLoadError> {
        let key = normalize_res_path(canonical_path)
            .map_err(|_| ResourceLoadError::InvalidPath(canonical_path.to_owned()))?;
        read_unpoisoned(&self.files)
            .get(&key)
            .cloned()
            .ok_or(ResourceLoadError::NotFound(key))
    }

    fn exists(&self, canonical_path: &str) -> bool {
        self.contains(canonical_path)
    }
}

/// [`ResourceSource`] backed by Foreplay's load-order [`ModOverlayVfs`].
#[derive(Clone, Debug)]
pub struct ModOverlayResourceSource {
    vfs: Arc<RwLock<ModOverlayVfs>>,
}

impl ModOverlayResourceSource {
    /// Wraps a shared [`ModOverlayVfs`] as a [`ResourceSource`].
    #[must_use]
    pub fn new(vfs: Arc<RwLock<ModOverlayVfs>>) -> Self {
        Self { vfs }
    }

    /// Returns a handle to the underlying [`ModOverlayVfs`].
    #[must_use]
    pub fn vfs(&self) -> &Arc<RwLock<ModOverlayVfs>> {
        &self.vfs
    }
}

impl ResourceSource for ModOverlayResourceSource {
    fn read_bytes(&self, canonical_path: &str) -> Result<Vec<u8>, ResourceLoadError> {
        let key = normalize_res_path(canonical_path)
            .map_err(|_| ResourceLoadError::InvalidPath(canonical_path.to_owned()))?;
        let guard = read_unpoisoned(&self.vfs);
        guard
            .resolve_file(&key)
            .map(ToOwned::to_owned)
            .ok_or(ResourceLoadError::NotFound(key))
    }

    fn exists(&self, canonical_path: &str) -> bool {
        let Ok(key) = normalize_res_path(canonical_path) else {
            return false;
        };
        read_unpoisoned(&self.vfs).resolve_file(&key).is_some()
    }
}

/// [`ResourceSource`] mapping canonical `res://` paths onto a sandboxed filesystem directory.
#[derive(Clone, Debug)]
pub struct DiskResourceSource {
    root: PathBuf,
}

impl DiskResourceSource {
    /// Creates a disk source rooted at `root`.
    #[must_use]
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// Returns the filesystem root directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    fn resolve_disk_path(&self, canonical_path: &str) -> Result<PathBuf, ResourceLoadError> {
        let normalized = normalize_res_path(canonical_path)
            .map_err(|_| ResourceLoadError::InvalidPath(canonical_path.to_owned()))?;
        let rel = normalized
            .strip_prefix("res://")
            .ok_or_else(|| ResourceLoadError::InvalidPath(canonical_path.to_owned()))?;
        Ok(self.root.join(rel))
    }
}

impl ResourceSource for DiskResourceSource {
    fn read_bytes(&self, canonical_path: &str) -> Result<Vec<u8>, ResourceLoadError> {
        let full_path = self.resolve_disk_path(canonical_path)?;
        std::fs::read(&full_path).map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                ResourceLoadError::NotFound(canonical_path.to_owned())
            } else {
                ResourceLoadError::Io {
                    path: canonical_path.to_owned(),
                    message: err.to_string(),
                }
            }
        })
    }

    fn exists(&self, canonical_path: &str) -> bool {
        self.resolve_disk_path(canonical_path)
            .is_ok_and(|p| p.is_file())
    }
}

/// Chains multiple [`ResourceSource`]s in descending priority order (first match wins).
#[derive(Debug, Default)]
pub struct LayeredResourceSource {
    sources: Vec<Arc<dyn ResourceSource>>,
}

impl LayeredResourceSource {
    /// Creates a layered source where earlier entries override later entries.
    #[must_use]
    pub fn new(sources: Vec<Arc<dyn ResourceSource>>) -> Self {
        Self { sources }
    }
}

impl ResourceSource for LayeredResourceSource {
    fn read_bytes(&self, canonical_path: &str) -> Result<Vec<u8>, ResourceLoadError> {
        let mut last_err = None;
        for src in &self.sources {
            match src.read_bytes(canonical_path) {
                Ok(bytes) => return Ok(bytes),
                Err(ResourceLoadError::NotFound(_)) => continue,
                Err(err) => last_err = Some(err),
            }
        }
        Err(last_err.unwrap_or_else(|| ResourceLoadError::NotFound(canonical_path.to_owned())))
    }

    fn exists(&self, canonical_path: &str) -> bool {
        self.sources.iter().any(|s| s.exists(canonical_path))
    }
}

// ============================================================================
// Two-Stage Format Loader (`Mirrors ResourceFormatLoader (core/io/resource_loader.h)`)
// ============================================================================

/// Result of Stage 1 (`parse_stage`) before dependencies are loaded.
#[derive(Clone, Debug)]
pub struct ParsedResourceStage {
    /// Direct dependency paths (`res://...` or `uid://...`) required before Stage 2 finalization.
    pub dependencies: Vec<String>,
    /// Optional decoded payload when finalization does not require inspecting dependency payloads.
    pub payload: Option<ResourcePayload>,
    /// Memory footprint in bytes accounted against [`ResidencyBudget`].
    pub resident_bytes: usize,
    /// Resource type classification (e.g., `"IrScene"`, `"GlbAsset"`, `"BvhClip"`, `"Json"`).
    pub type_hint: String,
}

/// Result of Stage 2 (`finalize_stage`) after all direct dependencies are resident.
#[derive(Clone, Debug)]
pub struct FinalizedResource {
    pub payload: ResourcePayload,
    pub resident_bytes: usize,
    pub type_hint: String,
}

/// Extensible two-stage resource decoder.
///
/// `Mirrors ResourceFormatLoader (core/io/resource_loader.h)` with explicit two-stage
/// dependency extraction so worker threads never block waiting on child resources.
pub trait ResourceFormatLoader: Send + Sync + fmt::Debug {
    /// Diagnostic loader name.
    fn name(&self) -> &str;

    /// Returns `true` if this loader handles `canonical_path` (and optional `type_hint`).
    fn recognizes(&self, canonical_path: &str, type_hint: Option<&str>) -> bool;

    /// Stage 1: Parse header/bytes and return direct dependencies plus optional early payload.
    fn parse_stage(
        &self,
        canonical_path: &str,
        bytes: &[u8],
    ) -> Result<ParsedResourceStage, ResourceLoadError>;

    /// Stage 2: Finalize the resource once every direct dependency is loaded and resident.
    fn finalize_stage(
        &self,
        canonical_path: &str,
        bytes: &[u8],
        stage: ParsedResourceStage,
        resolved_deps: &BTreeMap<String, LoadedResourceView>,
    ) -> Result<FinalizedResource, ResourceLoadError> {
        let _ = (bytes, resolved_deps);
        let payload = stage
            .payload
            .ok_or_else(|| ResourceLoadError::DecodeError {
                path: canonical_path.to_owned(),
                message: "format loader returned no payload in parse_stage or finalize_stage"
                    .into(),
            })?;
        Ok(FinalizedResource {
            payload,
            resident_bytes: stage.resident_bytes,
            type_hint: stage.type_hint,
        })
    }
}

/// Built-in decoder for Foreplay `.fscn` scene files with automatic `instance_scene` and
/// `IrValue::ResourcePath` dependency extraction.
#[derive(Clone, Copy, Debug, Default)]
pub struct FscnFormatLoader;

impl ResourceFormatLoader for FscnFormatLoader {
    fn name(&self) -> &str {
        "FscnFormatLoader"
    }

    fn recognizes(&self, canonical_path: &str, type_hint: Option<&str>) -> bool {
        canonical_path.ends_with(".fscn") || type_hint == Some("IrScene")
    }

    fn parse_stage(
        &self,
        canonical_path: &str,
        bytes: &[u8],
    ) -> Result<ParsedResourceStage, ResourceLoadError> {
        let text = std::str::from_utf8(bytes).map_err(|err| decode_err(canonical_path, err))?;
        let scene = IrScene::from_fscn_str(text).map_err(|err| decode_err(canonical_path, err))?;
        let dependencies = extract_fscn_dependencies(&scene);
        let resident_bytes = bytes.len().max(scene.nodes.len() * 128 + 64);
        Ok(ParsedResourceStage {
            dependencies,
            payload: Some(ResourcePayload::Scene(Arc::new(scene))),
            resident_bytes,
            type_hint: "IrScene".to_owned(),
        })
    }
}

fn extract_fscn_dependencies(scene: &IrScene) -> Vec<String> {
    let mut deps = Vec::new();
    for node in scene.nodes.values() {
        if let Some(inst) = &node.instance_scene {
            deps.push(inst.clone());
        }
        for value in node.properties.values() {
            collect_ir_value_resource_paths(value, &mut deps);
        }
    }
    deps
}

fn collect_ir_value_resource_paths(value: &IrValue, out: &mut Vec<String>) {
    match value {
        IrValue::ResourcePath(path) => out.push(path.clone()),
        IrValue::Array(items) => {
            for item in items {
                collect_ir_value_resource_paths(item, out);
            }
        }
        IrValue::Map(map) => {
            for item in map.values() {
                collect_ir_value_resource_paths(item, out);
            }
        }
        _ => {}
    }
}

/// Built-in decoder for binary `.glb` and embedded `.gltf` assets via [`load_glb_or_gltf_bytes`].
#[derive(Clone, Copy, Debug, Default)]
pub struct GlbFormatLoader;

impl ResourceFormatLoader for GlbFormatLoader {
    fn name(&self) -> &str {
        "GlbFormatLoader"
    }

    fn recognizes(&self, canonical_path: &str, type_hint: Option<&str>) -> bool {
        canonical_path.ends_with(".glb")
            || canonical_path.ends_with(".gltf")
            || type_hint == Some("GlbAsset")
    }

    fn parse_stage(
        &self,
        canonical_path: &str,
        bytes: &[u8],
    ) -> Result<ParsedResourceStage, ResourceLoadError> {
        let asset = load_glb_or_gltf_bytes(bytes).map_err(|err| decode_err(canonical_path, err))?;
        let mesh_bytes: usize = asset
            .meshes
            .iter()
            .flat_map(|m| m.primitives.iter())
            .map(|p| {
                p.positions.len() * 12
                    + p.normals.len() * 12
                    + p.uvs.len() * 8
                    + p.tangents.len() * 16
                    + p.joints_0.len() * 8
                    + p.weights_0.len() * 16
                    + p.indices.as_ref().map_or(0, Vec::len) * 4
            })
            .sum();
        let resident_bytes = bytes.len().max(mesh_bytes);
        Ok(ParsedResourceStage {
            dependencies: Vec::new(),
            payload: Some(ResourcePayload::Glb(Arc::new(asset))),
            resident_bytes,
            type_hint: "GlbAsset".to_owned(),
        })
    }
}

/// Built-in decoder for `.bvh` motion-capture clips via [`parse_bvh`].
#[derive(Clone, Copy, Debug, Default)]
pub struct BvhFormatLoader;

impl ResourceFormatLoader for BvhFormatLoader {
    fn name(&self) -> &str {
        "BvhFormatLoader"
    }

    fn recognizes(&self, canonical_path: &str, type_hint: Option<&str>) -> bool {
        canonical_path.ends_with(".bvh") || type_hint == Some("BvhClip")
    }

    fn parse_stage(
        &self,
        canonical_path: &str,
        bytes: &[u8],
    ) -> Result<ParsedResourceStage, ResourceLoadError> {
        let text = std::str::from_utf8(bytes).map_err(|err| decode_err(canonical_path, err))?;
        let clip = parse_bvh(text).map_err(|err| decode_err(canonical_path, err))?;
        let frame_bytes = clip.frames.iter().map(|f| f.len() * 4).sum::<usize>();
        let resident_bytes = bytes.len().max(frame_bytes + clip.joints.len() * 64);
        Ok(ParsedResourceStage {
            dependencies: Vec::new(),
            payload: Some(ResourcePayload::Bvh(Arc::new(clip))),
            resident_bytes,
            type_hint: "BvhClip".to_owned(),
        })
    }
}

/// Built-in JSON resource & dependency manifest decoder (`.json`, `.res.json`).
///
/// Recognizes optional `"dependencies"` / `"depends_on"` string arrays for DAG resolution
/// and optional `"resident_bytes"` integer overrides for streaming budget accounting.
#[derive(Clone, Copy, Debug, Default)]
pub struct JsonManifestFormatLoader;

impl ResourceFormatLoader for JsonManifestFormatLoader {
    fn name(&self) -> &str {
        "JsonManifestFormatLoader"
    }

    fn recognizes(&self, canonical_path: &str, type_hint: Option<&str>) -> bool {
        canonical_path.ends_with(".json") || type_hint == Some("Json")
    }

    fn parse_stage(
        &self,
        canonical_path: &str,
        bytes: &[u8],
    ) -> Result<ParsedResourceStage, ResourceLoadError> {
        let value: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|err| decode_err(canonical_path, err))?;

        let mut dependencies = Vec::new();
        for key in ["dependencies", "depends_on"] {
            if let Some(arr) = value.get(key).and_then(serde_json::Value::as_array) {
                for item in arr {
                    if let Some(dep) = item.as_str() {
                        dependencies.push(dep.to_owned());
                    }
                }
            }
        }

        let resident_bytes = value
            .get("resident_bytes")
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(bytes.len());

        let type_hint = value
            .get("type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("Json")
            .to_owned();

        Ok(ParsedResourceStage {
            dependencies,
            payload: Some(ResourcePayload::Json(Arc::new(value))),
            resident_bytes,
            type_hint,
        })
    }
}

/// Fallback loader storing raw immutable bytes for any unrecognized extension.
#[derive(Clone, Copy, Debug, Default)]
pub struct RawBytesFormatLoader;

impl ResourceFormatLoader for RawBytesFormatLoader {
    fn name(&self) -> &str {
        "RawBytesFormatLoader"
    }

    fn recognizes(&self, _canonical_path: &str, _type_hint: Option<&str>) -> bool {
        true
    }

    fn parse_stage(
        &self,
        _canonical_path: &str,
        bytes: &[u8],
    ) -> Result<ParsedResourceStage, ResourceLoadError> {
        Ok(ParsedResourceStage {
            dependencies: Vec::new(),
            payload: Some(ResourcePayload::Bytes(Arc::from(bytes))),
            resident_bytes: bytes.len(),
            type_hint: "Bytes".to_owned(),
        })
    }
}

// ============================================================================
// Cycle-Safe Dependency DAG
// ============================================================================

/// Deterministic directed dependency graph (`parent -> dependencies`) with explicit
/// cycle path reporting and leaves-first topological ordering.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DependencyDag {
    /// Forward edges: resource -> direct dependencies.
    edges: BTreeMap<String, BTreeSet<String>>,
    /// Reverse edges: resource -> direct dependents.
    reverse: BTreeMap<String, BTreeSet<String>>,
}

impl DependencyDag {
    /// Creates an empty [`DependencyDag`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Ensures `node` exists in the graph.
    pub fn add_node(&mut self, node: impl Into<String>) {
        let n = node.into();
        self.edges.entry(n.clone()).or_default();
        self.reverse.entry(n).or_default();
    }

    /// Adds a directed dependency edge `from -> to` (`from` depends on `to`).
    pub fn add_edge(&mut self, from: impl Into<String>, to: impl Into<String>) {
        let f = from.into();
        let t = to.into();
        self.edges.entry(f.clone()).or_default().insert(t.clone());
        self.edges.entry(t.clone()).or_default();
        self.reverse.entry(t).or_default().insert(f.clone());
        self.reverse.entry(f).or_default();
    }

    /// Replaces the complete set of direct dependencies for `node`.
    pub fn set_dependencies(
        &mut self,
        node: impl Into<String>,
        deps: impl IntoIterator<Item = String>,
    ) {
        let n = node.into();
        let new_deps: BTreeSet<String> = deps.into_iter().collect();
        if let Some(old_deps) = self.edges.insert(n.clone(), BTreeSet::new()) {
            for dep in old_deps {
                if let Some(rev) = self.reverse.get_mut(&dep) {
                    rev.remove(&n);
                }
            }
        }
        self.reverse.entry(n.clone()).or_default();
        for dep in &new_deps {
            self.edges.entry(dep.clone()).or_default();
            self.reverse
                .entry(dep.clone())
                .or_default()
                .insert(n.clone());
        }
        self.edges.insert(n, new_deps);
    }

    /// Removes `node` and all incident edges from the graph.
    pub fn remove_node(&mut self, node: &str) {
        if let Some(deps) = self.edges.remove(node) {
            for dep in deps {
                if let Some(rev) = self.reverse.get_mut(&dep) {
                    rev.remove(node);
                }
            }
        }
        if let Some(parents) = self.reverse.remove(node) {
            for parent in parents {
                if let Some(fwd) = self.edges.get_mut(&parent) {
                    fwd.remove(node);
                }
            }
        }
    }

    /// Checks whether adding edge `from -> to` would form a cycle, returning the exact
    /// closed cycle path `[from, to, ..., from]` if so.
    #[must_use]
    pub fn detect_cycle_for_edge(&self, from: &str, to: &str) -> Option<Vec<String>> {
        if from == to {
            return Some(vec![from.to_owned(), to.to_owned()]);
        }
        let mut stack = vec![from, to];
        let mut visited = BTreeSet::from([to]);
        if self.dfs_find_target(to, from, &mut visited, &mut stack) {
            Some(stack.into_iter().map(str::to_owned).collect())
        } else {
            None
        }
    }

    fn dfs_find_target<'a>(
        &'a self,
        current: &str,
        target: &'a str,
        visited: &mut BTreeSet<&'a str>,
        stack: &mut Vec<&'a str>,
    ) -> bool {
        let Some(neighbors) = self.edges.get(current) else {
            return false;
        };
        for next in neighbors {
            let next_str = next.as_str();
            if next_str == target {
                stack.push(target);
                return true;
            }
            if visited.insert(next_str) {
                stack.push(next_str);
                if self.dfs_find_target(next_str, target, visited, stack) {
                    return true;
                }
                stack.pop();
            }
        }
        false
    }

    /// Validates the entire graph is acyclic; returns `Err(cycle_path)` on the first cycle found.
    pub fn validate_acyclic(&self) -> Result<(), Vec<String>> {
        self.topological_sort().map(|_| ())
    }

    /// Computes a deterministic leaves-first topological ordering of all nodes
    /// (every dependency appears strictly before its dependents), or `Err(cycle_path)`.
    pub fn topological_sort(&self) -> Result<Vec<String>, Vec<String>> {
        let mut color: BTreeMap<&str, u8> = BTreeMap::new();
        let mut stack: Vec<&str> = Vec::new();
        let mut order: Vec<String> = Vec::with_capacity(self.edges.len());

        for node in self.edges.keys() {
            if color.get(node.as_str()).copied().unwrap_or(0) == 0 {
                self.dfs_topo(node, &mut color, &mut stack, &mut order)?;
            }
        }
        Ok(order)
    }

    /// Computes a deterministic leaves-first topological ordering for the reachable
    /// subgraph rooted at `root` (ending with `root`), or `Err(cycle_path)`.
    pub fn topological_subgraph(&self, root: &str) -> Result<Vec<String>, Vec<String>> {
        let Some((root_key, _)) = self.edges.get_key_value(root) else {
            return Ok(Vec::new());
        };
        let mut color: BTreeMap<&str, u8> = BTreeMap::new();
        let mut stack: Vec<&str> = Vec::new();
        let mut order: Vec<String> = Vec::new();
        self.dfs_topo(root_key.as_str(), &mut color, &mut stack, &mut order)?;
        Ok(order)
    }

    fn dfs_topo<'a>(
        &'a self,
        node: &'a str,
        color: &mut BTreeMap<&'a str, u8>,
        stack: &mut Vec<&'a str>,
        order: &mut Vec<String>,
    ) -> Result<(), Vec<String>> {
        color.insert(node, 1); // Gray (active recursion stack)
        stack.push(node);

        if let Some(deps) = self.edges.get(node) {
            for dep in deps {
                let dep_str = dep.as_str();
                match color.get(dep_str).copied().unwrap_or(0) {
                    0 => self.dfs_topo(dep_str, color, stack, order)?,
                    1 => {
                        let start = stack.iter().position(|&s| s == dep_str).unwrap_or(0);
                        let mut cycle: Vec<String> =
                            stack[start..].iter().map(|&s| s.to_owned()).collect();
                        cycle.push(dep.clone());
                        return Err(cycle);
                    }
                    _ => {}
                }
            }
        }

        stack.pop();
        color.insert(node, 2); // Black (done)
        order.push(node.to_owned());
        Ok(())
    }

    /// Returns all direct dependencies of `node` in deterministic sorted order.
    #[must_use]
    pub fn direct_dependencies(&self, node: &str) -> Vec<String> {
        self.edges
            .get(node)
            .map(|s| s.iter().cloned().collect())
            .unwrap_or_default()
    }

    /// Returns all direct dependents of `node` in deterministic sorted order.
    #[must_use]
    pub fn direct_dependents(&self, node: &str) -> Vec<String> {
        self.reverse
            .get(node)
            .map(|s| s.iter().cloned().collect())
            .unwrap_or_default()
    }

    /// Returns all transitive dependents of `node` (BFS order from direct parents outward).
    #[must_use]
    pub fn transitive_dependents(&self, node: &str) -> Vec<String> {
        let mut visited: BTreeSet<&str> = BTreeSet::new();
        let mut queue: VecDeque<&str> = VecDeque::new();
        let mut out = Vec::new();
        if let Some(parents) = self.reverse.get(node) {
            for parent in parents {
                if visited.insert(parent.as_str()) {
                    queue.push_back(parent.as_str());
                }
            }
        }
        while let Some(curr) = queue.pop_front() {
            out.push(curr.to_owned());
            if let Some(parents) = self.reverse.get(curr) {
                for parent in parents {
                    if visited.insert(parent.as_str()) {
                        queue.push_back(parent.as_str());
                    }
                }
            }
        }
        out
    }

    /// Number of nodes tracked in this DAG.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.edges.len()
    }

    /// Total number of directed dependency edges.
    #[must_use]
    pub fn edge_count(&self) -> usize {
        self.edges.values().map(BTreeSet::len).sum()
    }
}

// ============================================================================
// Telemetry, Eviction & Hot-Reload Reports
// ============================================================================

/// Record describing a single resource reclaimed by deterministic budget eviction.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvictedResource {
    pub canonical_path: String,
    pub uid: ResourceUid,
    pub priority: LoadPriority,
    pub freed_bytes: usize,
    pub last_access_seq: u64,
}

/// Kind of content change detected during hot-reload scanning.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HotReloadChangeKind {
    Modified { old_hash: u64, new_hash: u64 },
    Removed,
}

/// Detected change for a single resident resource plus its transitive dependents.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HotReloadChange {
    pub canonical_path: String,
    pub uid: ResourceUid,
    pub kind: HotReloadChangeKind,
    pub affected_dependents: Vec<String>,
}

/// Result of [`ResourceLoader::poll_hot_reload`].
#[derive(Clone, Debug)]
pub struct HotReloadReport {
    pub changes: Vec<HotReloadChange>,
    pub reloaded_paths: Vec<String>,
    pub removed_paths: Vec<String>,
    pub handles: Vec<ResourceLoadHandle>,
}

impl HotReloadReport {
    /// Blocks until every reload scheduled by this hot-reload poll completes.
    pub fn wait_all(&self) -> Result<Vec<ResourceGuard>, ResourceLoadError> {
        let mut guards = Vec::with_capacity(self.handles.len());
        for handle in &self.handles {
            guards.push(handle.wait()?);
        }
        Ok(guards)
    }

    /// Returns `true` if no changes were detected.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.changes.is_empty()
    }
}

/// Live reference counts and eviction eligibility for a resident resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceRefCounts {
    /// Number of active external [`ResourceGuard`] handles.
    pub external_refs: usize,
    /// Number of resident parent resources depending on this sub-resource.
    pub dag_dependents: usize,
    /// Number of currently in-flight parent loads pinning this sub-resource.
    pub in_flight_dependents: usize,
    /// Explicit manual pin flag.
    pub pinned: bool,
    /// Sum of external + DAG + in-flight references.
    pub total_refs: usize,
    /// Whether this entry is currently eligible for [`ResidencyBudget`] eviction.
    pub evictable: bool,
}

/// Snapshot of loader counters and memory residency telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceLoaderStats {
    pub total_requests: u64,
    pub deduplicated_requests: u64,
    pub cache_hits: u64,
    pub completed_loads: u64,
    pub failed_loads: u64,
    pub cycle_rejections: u64,
    pub evictions: u64,
    pub evicted_bytes: u64,
    pub hot_reloads: u64,
    pub resident_count: usize,
    pub resident_bytes: usize,
    pub in_flight_count: usize,
    pub budget_max_bytes: usize,
}

// ============================================================================
// In-Flight Slot & Async `ResourceLoadHandle` (Future + Condvar Wait)
// ============================================================================

#[derive(Clone, Debug)]
struct CompletedSnapshot {
    resource: Arc<LoadedResource>,
    instance_id: u64,
}

#[derive(Debug)]
struct SlotCompletion {
    outcome: Option<Result<CompletedSnapshot, ResourceLoadError>>,
    wakers: Vec<Waker>,
}

#[derive(Debug)]
struct InFlightSlot {
    request_id: u64,
    canonical_path: String,
    uid: ResourceUid,
    completion: Mutex<SlotCompletion>,
    cv: Condvar,
}

impl InFlightSlot {
    fn new_pending(request_id: u64, canonical_path: String, uid: ResourceUid) -> Self {
        Self {
            request_id,
            canonical_path,
            uid,
            completion: Mutex::new(SlotCompletion {
                outcome: None,
                wakers: Vec::new(),
            }),
            cv: Condvar::new(),
        }
    }

    fn new_ready(
        request_id: u64,
        canonical_path: String,
        uid: ResourceUid,
        snapshot: CompletedSnapshot,
    ) -> Self {
        Self {
            request_id,
            canonical_path,
            uid,
            completion: Mutex::new(SlotCompletion {
                outcome: Some(Ok(snapshot)),
                wakers: Vec::new(),
            }),
            cv: Condvar::new(),
        }
    }

    /// Sets the completion outcome if still pending, returning any registered `Waker`s
    /// to wake outside all locks.
    fn complete(&self, result: Result<CompletedSnapshot, ResourceLoadError>) -> Vec<Waker> {
        let mut guard = lock_unpoisoned(&self.completion);
        if guard.outcome.is_some() {
            return Vec::new();
        }
        guard.outcome = Some(result);
        let wakers = std::mem::take(&mut guard.wakers);
        self.cv.notify_all();
        wakers
    }
}

/// Deduplicated handle & `std::future::Future` for an asynchronous resource load.
///
/// Multiple concurrent requests for the same canonical path or `uid://` alias share
/// the exact same underlying in-flight slot (`request_id`).
#[derive(Clone)]
pub struct ResourceLoadHandle {
    core: Arc<LoaderCore>,
    slot: Arc<InFlightSlot>,
}

impl ResourceLoadHandle {
    /// Canonical `res://` path of the requested resource.
    #[must_use]
    pub fn canonical_path(&self) -> &str {
        &self.slot.canonical_path
    }

    /// Canonical [`ResourceUid`] of the requested resource.
    #[must_use]
    pub fn uid(&self) -> ResourceUid {
        self.slot.uid
    }

    /// Deduplicated in-flight request ID shared by coalesced callers.
    #[must_use]
    pub fn request_id(&self) -> u64 {
        self.slot.request_id
    }

    /// Queries the live status of this specific handle's load.
    #[must_use]
    pub fn status(&self) -> ThreadLoadStatus {
        let guard = lock_unpoisoned(&self.slot.completion);
        match &guard.outcome {
            Some(Ok(_)) => ThreadLoadStatus::Loaded(1.0),
            Some(Err(_)) => ThreadLoadStatus::Failed,
            None => ThreadLoadStatus::InProgress,
        }
    }

    /// Queries live DAG-aware fractional progress in `[0.0, 1.0]`.
    #[must_use]
    pub fn progress(&self) -> f32 {
        let mut p = 0.0;
        let _ = self
            .core
            .load_threaded_get_status(&self.slot.canonical_path, Some(&mut p));
        p
    }

    /// Non-blocking check returning `Ok(Some(guard))` if ready, `Ok(None)` if in progress,
    /// or `Err(err)` if the load failed.
    pub fn try_get(&self) -> Result<Option<ResourceGuard>, ResourceLoadError> {
        let outcome = lock_unpoisoned(&self.slot.completion).outcome.clone();
        match outcome {
            Some(Ok(snapshot)) => Ok(Some(self.core.lease_guard_from_snapshot(snapshot))),
            Some(Err(err)) => Err(err),
            None => Ok(None),
        }
    }

    /// Blocks via `Condvar` (zero busy-wait) until this load completes or fails.
    pub fn wait(&self) -> Result<ResourceGuard, ResourceLoadError> {
        let mut guard = lock_unpoisoned(&self.slot.completion);
        loop {
            if let Some(outcome) = guard.outcome.clone() {
                drop(guard);
                return outcome.map(|snap| self.core.lease_guard_from_snapshot(snap));
            }
            guard = self
                .slot
                .cv
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    /// Blocks via `Condvar` up to `timeout` waiting for completion.
    pub fn wait_timeout(&self, timeout: Duration) -> Result<ResourceGuard, ResourceLoadError> {
        let deadline = Instant::now() + timeout;
        let mut guard = lock_unpoisoned(&self.slot.completion);
        loop {
            if let Some(outcome) = guard.outcome.clone() {
                drop(guard);
                return outcome.map(|snap| self.core.lease_guard_from_snapshot(snap));
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(ResourceLoadError::Timeout(self.slot.canonical_path.clone()));
            }
            let remaining = deadline.saturating_duration_since(now);
            let (next_guard, wait_res) = self
                .slot
                .cv
                .wait_timeout(guard, remaining)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard = next_guard;
            if wait_res.timed_out() && guard.outcome.is_none() {
                return Err(ResourceLoadError::Timeout(self.slot.canonical_path.clone()));
            }
        }
    }
}

impl Future for ResourceLoadHandle {
    type Output = Result<ResourceGuard, ResourceLoadError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let outcome = {
            let mut guard = lock_unpoisoned(&self.slot.completion);
            if let Some(res) = guard.outcome.clone() {
                Some(res)
            } else {
                if !guard.wakers.iter().any(|w| w.will_wake(cx.waker())) {
                    guard.wakers.push(cx.waker().clone());
                }
                None
            }
        };

        match outcome {
            Some(Ok(snapshot)) => Poll::Ready(Ok(self.core.lease_guard_from_snapshot(snapshot))),
            Some(Err(err)) => Poll::Ready(Err(err)),
            None => Poll::Pending,
        }
    }
}

impl fmt::Debug for ResourceLoadHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResourceLoadHandle")
            .field("canonical_path", &self.slot.canonical_path)
            .field("uid", &self.slot.uid)
            .field("request_id", &self.slot.request_id)
            .field("status", &self.status())
            .finish()
    }
}

// ============================================================================
// Internal Scheduler State Machine & Worker Pool
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WorkKind {
    Parse,
    Finalize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct WorkItem {
    priority: LoadPriority,
    ticket_seq: u64,
    kind: WorkKind,
    canonical_path: String,
    request_id: u64,
}

impl Ord for WorkItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap: higher priority wins; within same priority, smaller ticket_seq (older) wins.
        self.priority
            .cmp(&other.priority)
            .then_with(|| other.ticket_seq.cmp(&self.ticket_seq))
            .then_with(|| other.request_id.cmp(&self.request_id))
            .then_with(|| other.canonical_path.cmp(&self.canonical_path))
    }
}

impl PartialOrd for WorkItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JobPhase {
    QueuedParse,
    RunningParse,
    WaitingDependencies,
    QueuedFinalize,
    RunningFinalize,
}

struct InFlightJob {
    request_id: u64,
    ticket_seq: u64,
    canonical_path: String,
    uid: ResourceUid,
    type_hint: Option<String>,
    priority: LoadPriority,
    phase: JobPhase,
    is_hot_reload: bool,
    slot: Arc<InFlightSlot>,
    /// Populated once Stage 1 finishes.
    raw_bytes: Option<Vec<u8>>,
    content_hash: Option<u64>,
    parsed_stage: Option<ParsedResourceStage>,
    loader_index: Option<usize>,
    /// Canonical deduplicated direct dependency list discovered in Stage 1.
    dependencies: Vec<String>,
    /// Subset of `dependencies` still in-flight (waiting to complete).
    pending_dependencies: BTreeSet<String>,
    /// In-flight parents waiting on THIS job to complete.
    waiting_parents: BTreeSet<String>,
}

impl fmt::Debug for InFlightJob {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InFlightJob")
            .field("request_id", &self.request_id)
            .field("canonical_path", &self.canonical_path)
            .field("priority", &self.priority)
            .field("phase", &self.phase)
            .field("pending_dependencies", &self.pending_dependencies.len())
            .field("waiting_parents", &self.waiting_parents.len())
            .finish()
    }
}

struct ResidentEntry {
    instance_id: u64,
    resource: Arc<LoadedResource>,
    priority: LoadPriority,
    last_access_seq: u64,
    external_refs: usize,
    /// Resident parent paths holding a DAG sub-resource reference to this resource.
    dependents: BTreeSet<String>,
    /// Currently in-flight parent paths pinning this resource until they finish or fail.
    in_flight_dependents: BTreeSet<String>,
    pinned: bool,
}

impl fmt::Debug for ResidentEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResidentEntry")
            .field("canonical_path", &self.resource.canonical_path)
            .field("instance_id", &self.instance_id)
            .field("priority", &self.priority)
            .field("resident_bytes", &self.resource.resident_bytes)
            .field("external_refs", &self.external_refs)
            .field("dependents", &self.dependents.len())
            .field("in_flight_dependents", &self.in_flight_dependents.len())
            .field("pinned", &self.pinned)
            .finish()
    }
}

impl ResidentEntry {
    fn is_evictable(&self, budget: ResidencyBudget, exempt_path: Option<&str>) -> bool {
        if exempt_path == Some(self.resource.canonical_path.as_str()) {
            return false;
        }
        if !budget.evict_critical && self.priority == LoadPriority::Critical {
            return false;
        }
        self.external_refs == 0
            && self.dependents.is_empty()
            && self.in_flight_dependents.is_empty()
            && !self.pinned
    }
}

#[derive(Debug)]
struct LoaderState {
    shutdown: bool,
    budget: ResidencyBudget,
    uid_registry: ResourceUidRegistry,
    next_request_id: u64,
    next_ticket_seq: u64,
    next_instance_id: u64,
    access_clock: u64,
    total_resident_bytes: usize,
    resident: BTreeMap<String, ResidentEntry>,
    in_flight: BTreeMap<String, InFlightJob>,
    failed: BTreeMap<String, ResourceLoadError>,
    work_queue: BinaryHeap<WorkItem>,
    stats: ResourceLoaderStats,
    /// Pre-reserved scratch buffers reused across priority escalation and cycle passes.
    scratch_queue: Vec<String>,
    scratch_visited: BTreeSet<String>,
}

impl LoaderState {
    fn new(budget: ResidencyBudget) -> Self {
        let stats = ResourceLoaderStats {
            budget_max_bytes: budget.max_bytes,
            ..Default::default()
        };
        Self {
            shutdown: false,
            budget,
            uid_registry: ResourceUidRegistry::new(),
            next_request_id: 1,
            next_ticket_seq: 1,
            next_instance_id: 1,
            access_clock: 1,
            total_resident_bytes: 0,
            resident: BTreeMap::new(),
            in_flight: BTreeMap::new(),
            failed: BTreeMap::new(),
            work_queue: BinaryHeap::new(),
            stats,
            scratch_queue: Vec::with_capacity(16),
            scratch_visited: BTreeSet::new(),
        }
    }

    fn alloc_request_id(&mut self) -> u64 {
        let id = self.next_request_id;
        self.next_request_id += 1;
        id
    }

    fn alloc_ticket_seq(&mut self) -> u64 {
        let seq = self.next_ticket_seq;
        self.next_ticket_seq += 1;
        seq
    }

    fn alloc_instance_id(&mut self) -> u64 {
        let id = self.next_instance_id;
        self.next_instance_id += 1;
        id
    }

    fn tick_access_clock(&mut self) -> u64 {
        let seq = self.access_clock;
        self.access_clock += 1;
        seq
    }

    /// Returns outgoing dependency edges for cycle detection across active in-flight
    /// and resident graphs.
    fn current_edges_of<'a>(&'a self, node: &str) -> Option<&'a [String]> {
        if let Some(job) = self.in_flight.get(node) {
            if job.parsed_stage.is_some() {
                return Some(&job.dependencies);
            }
            return None;
        }
        self.resident
            .get(node)
            .map(|entry| entry.resource.dependencies.as_slice())
    }

    /// Checks whether adding edge `from -> to` would form a cycle in the combined
    /// live (in-flight + resident) dependency graph, returning the exact cycle path.
    fn detect_live_cycle(&self, from: &str, to: &str) -> Option<Vec<String>> {
        if from == to {
            return Some(vec![from.to_owned(), to.to_owned()]);
        }
        let mut stack = vec![from, to];
        let mut visited = BTreeSet::from([to]);
        if self.dfs_live_cycle(to, from, &mut visited, &mut stack) {
            Some(stack.into_iter().map(str::to_owned).collect())
        } else {
            None
        }
    }

    fn dfs_live_cycle<'a>(
        &'a self,
        current: &str,
        target: &'a str,
        visited: &mut BTreeSet<&'a str>,
        stack: &mut Vec<&'a str>,
    ) -> bool {
        let Some(deps) = self.current_edges_of(current) else {
            return false;
        };
        for dep in deps {
            let dep_str = dep.as_str();
            if dep_str == target {
                stack.push(target);
                return true;
            }
            if visited.insert(dep_str) {
                stack.push(dep_str);
                if self.dfs_live_cycle(dep_str, target, visited, stack) {
                    return true;
                }
                stack.pop();
            }
        }
        false
    }

    fn build_resident_dag(&self) -> DependencyDag {
        let mut dag = DependencyDag::new();
        for (path, entry) in &self.resident {
            dag.add_node(path.clone());
            for dep in &entry.resource.dependencies {
                dag.add_edge(path.clone(), dep.clone());
            }
        }
        dag
    }
}

struct LoaderCore {
    source: Arc<dyn ResourceSource>,
    format_loaders: RwLock<Vec<Arc<dyn ResourceFormatLoader>>>,
    state: Mutex<LoaderState>,
    queue_cv: Condvar,
}

impl fmt::Debug for LoaderCore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = lock_unpoisoned(&self.state);
        f.debug_struct("LoaderCore")
            .field("source", &self.source)
            .field("resident_count", &state.resident.len())
            .field("in_flight_count", &state.in_flight.len())
            .field("resident_bytes", &state.total_resident_bytes)
            .field("budget", &state.budget)
            .finish()
    }
}

impl LoaderCore {
    fn select_format_loader(
        &self,
        canonical_path: &str,
        type_hint: Option<&str>,
    ) -> (usize, Arc<dyn ResourceFormatLoader>) {
        let loaders = read_unpoisoned(&self.format_loaders);
        for (idx, loader) in loaders.iter().enumerate() {
            if loader.recognizes(canonical_path, type_hint) {
                return (idx, Arc::clone(loader));
            }
        }
        // Fallback always exists at the end of `format_loaders`.
        let last = loaders.len().saturating_sub(1);
        (last, Arc::clone(&loaders[last]))
    }

    fn loader_by_index(&self, index: usize) -> Option<Arc<dyn ResourceFormatLoader>> {
        read_unpoisoned(&self.format_loaders).get(index).cloned()
    }

    fn lease_guard_from_snapshot(self: &Arc<Self>, snapshot: CompletedSnapshot) -> ResourceGuard {
        let attached = {
            let mut state = lock_unpoisoned(&self.state);
            let tick = state.tick_access_clock();
            if let Some(entry) = state.resident.get_mut(&snapshot.resource.canonical_path)
                && entry.instance_id == snapshot.instance_id
            {
                entry.external_refs += 1;
                entry.last_access_seq = tick;
                true
            } else {
                false
            }
        };
        ResourceGuard {
            core: Arc::clone(self),
            resource: snapshot.resource,
            instance_id: snapshot.instance_id,
            attached,
        }
    }

    fn load_threaded_get_status(
        &self,
        path_or_uid: &str,
        progress: Option<&mut f32>,
    ) -> ThreadLoadStatus {
        let state = lock_unpoisoned(&self.state);
        let Ok((canonical_path, _)) = state.uid_registry.resolve_canonical(path_or_uid) else {
            if let Some(p) = progress {
                *p = 0.0;
            }
            return ThreadLoadStatus::InvalidResource;
        };

        if state.in_flight.contains_key(&canonical_path) {
            if let Some(p) = progress {
                *p = compute_dag_progress(&state, &canonical_path);
            }
            return ThreadLoadStatus::InProgress;
        }
        if state.failed.contains_key(&canonical_path) {
            if let Some(p) = progress {
                *p = 0.0;
            }
            return ThreadLoadStatus::Failed;
        }
        if state.resident.contains_key(&canonical_path) {
            if let Some(p) = progress {
                *p = 1.0;
            }
            return ThreadLoadStatus::Loaded(1.0);
        }
        if let Some(p) = progress {
            *p = 0.0;
        }
        ThreadLoadStatus::InvalidResource
    }
}

fn compute_dag_progress<'a>(state: &'a LoaderState, root: &'a str) -> f32 {
    let mut visited: BTreeSet<&'a str> = BTreeSet::from([root]);
    let mut queue: VecDeque<&'a str> = VecDeque::from([root]);

    let mut total_nodes = 0usize;
    let mut weighted_sum = 0.0f32;

    while let Some(node) = queue.pop_front() {
        total_nodes += 1;
        let deps: &[String] = if let Some(job) = state.in_flight.get(node) {
            weighted_sum += match job.phase {
                JobPhase::QueuedParse => 0.05,
                JobPhase::RunningParse => 0.25,
                JobPhase::WaitingDependencies => 0.50,
                JobPhase::QueuedFinalize | JobPhase::RunningFinalize => 0.75,
            };
            &job.dependencies
        } else if let Some(entry) = state.resident.get(node) {
            weighted_sum += 1.0;
            &entry.resource.dependencies
        } else {
            continue;
        };
        for dep in deps {
            if visited.insert(dep.as_str()) {
                queue.push_back(dep.as_str());
            }
        }
    }

    if total_nodes == 0 {
        return 0.0;
    }
    (weighted_sum / total_nodes as f32).clamp(0.0, 0.99)
}

fn enqueue_or_dedup_locked(
    state: &mut LoaderState,
    canonical_path: String,
    uid: ResourceUid,
    type_hint: Option<String>,
    priority: LoadPriority,
    is_hot_reload: bool,
    count_as_request: bool,
) -> (Arc<InFlightSlot>, bool) {
    if count_as_request {
        state.stats.total_requests += 1;
    }

    // 1. Deduplicate against active in-flight job & promote priority if higher.
    if let Some(existing) = state.in_flight.get(&canonical_path) {
        let slot = Arc::clone(&existing.slot);
        let should_promote = priority > existing.priority;
        if count_as_request {
            state.stats.deduplicated_requests += 1;
        }
        if should_promote {
            promote_priority_locked(state, &canonical_path, priority);
            return (slot, true);
        }
        return (slot, false);
    }

    // 2. Return immediate hit if already resident and not force-reloading.
    let tick = state.access_clock;
    if !is_hot_reload && let Some(entry) = state.resident.get_mut(&canonical_path) {
        entry.last_access_seq = tick;
        if priority > entry.priority {
            entry.priority = priority;
        }
        let snapshot = CompletedSnapshot {
            resource: Arc::clone(&entry.resource),
            instance_id: entry.instance_id,
        };
        let _ = state.tick_access_clock();
        let req_id = state.alloc_request_id();
        if count_as_request {
            state.stats.cache_hits += 1;
        }
        let slot = Arc::new(InFlightSlot::new_ready(
            req_id,
            canonical_path,
            uid,
            snapshot,
        ));
        return (slot, false);
    }

    // 3. Create fresh in-flight job and push Parse work item to priority queue.
    state.failed.remove(&canonical_path);
    let request_id = state.alloc_request_id();
    let ticket_seq = state.alloc_ticket_seq();
    let slot = Arc::new(InFlightSlot::new_pending(
        request_id,
        canonical_path.clone(),
        uid,
    ));

    let job = InFlightJob {
        request_id,
        ticket_seq,
        canonical_path: canonical_path.clone(),
        uid,
        type_hint,
        priority,
        phase: JobPhase::QueuedParse,
        is_hot_reload,
        slot: Arc::clone(&slot),
        raw_bytes: None,
        content_hash: None,
        parsed_stage: None,
        loader_index: None,
        dependencies: Vec::new(),
        pending_dependencies: BTreeSet::new(),
        waiting_parents: BTreeSet::new(),
    };
    state.in_flight.insert(canonical_path.clone(), job);
    state.work_queue.push(WorkItem {
        priority,
        ticket_seq,
        kind: WorkKind::Parse,
        canonical_path,
        request_id,
    });
    (slot, true)
}

/// Transitively promotes priority on `root` and all in-flight dependencies (preventing
/// priority inversion when a `Critical` request arrives for an already-queued `Background` DAG).
fn promote_priority_locked(state: &mut LoaderState, root: &str, new_priority: LoadPriority) {
    state.scratch_visited.clear();
    state.scratch_queue.clear();
    if state.scratch_visited.insert(root.to_owned()) {
        state.scratch_queue.push(root.to_owned());
    }

    let mut cursor = 0usize;
    while cursor < state.scratch_queue.len() {
        if let Some(job) = state.in_flight.get_mut(&state.scratch_queue[cursor]) {
            if new_priority > job.priority {
                job.priority = new_priority;
                let work_kind = match job.phase {
                    JobPhase::QueuedParse => Some(WorkKind::Parse),
                    JobPhase::QueuedFinalize => Some(WorkKind::Finalize),
                    _ => None,
                };
                if let Some(kind) = work_kind {
                    state.work_queue.push(WorkItem {
                        priority: new_priority,
                        ticket_seq: job.ticket_seq,
                        kind,
                        canonical_path: job.canonical_path.clone(),
                        request_id: job.request_id,
                    });
                }
            }
            for dep in &job.dependencies {
                if state.scratch_visited.insert(dep.clone()) {
                    state.scratch_queue.push(dep.clone());
                }
            }
        }
        cursor += 1;
    }
}

/// Deterministically evicts unreferenced resources until resident bytes are within budget.
///
/// Repeatedly re-evaluates candidates because evicting a parent drops its sub-resource
/// DAG reference counts, making newly orphaned children eligible in the same pass.
/// Uses an `O((M + N) log N)` min-heap instead of repeatedly rescanning all resident entries.
fn evict_to_budget_locked(
    state: &mut LoaderState,
    exempt_path: Option<&str>,
) -> Vec<EvictedResource> {
    let budget = state.budget;
    if state.total_resident_bytes <= budget.high_water_bytes {
        return Vec::new();
    }

    #[derive(Eq, PartialEq)]
    struct Victim {
        primary: u64,
        secondary: u64,
        path: String,
    }
    impl Ord for Victim {
        fn cmp(&self, other: &Self) -> Ordering {
            // Reversed so BinaryHeap pops the smallest (evict-first) entry.
            other
                .primary
                .cmp(&self.primary)
                .then_with(|| other.secondary.cmp(&self.secondary))
                .then_with(|| other.path.cmp(&self.path))
        }
    }
    impl PartialOrd for Victim {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }
    let make_victim = |entry: &ResidentEntry| -> Victim {
        let prio = u64::from(entry.priority as u8);
        let (primary, secondary) = match budget.policy {
            EvictionPolicy::PriorityThenLru => (prio, entry.last_access_seq),
            EvictionPolicy::StrictLru => (entry.last_access_seq, prio),
        };
        Victim {
            primary,
            secondary,
            path: entry.resource.canonical_path.clone(),
        }
    };

    let mut heap: BinaryHeap<Victim> = state
        .resident
        .values()
        .filter(|entry| entry.is_evictable(budget, exempt_path))
        .map(make_victim)
        .collect();

    let mut evicted = Vec::new();
    while state.total_resident_bytes > budget.low_water_bytes {
        let Some(victim) = heap.pop() else {
            break;
        };
        let Some((owned_path, entry)) = state.resident.remove_entry(&victim.path) else {
            continue;
        };
        state.total_resident_bytes = state
            .total_resident_bytes
            .saturating_sub(entry.resource.resident_bytes);
        // Release sub-resource DAG reference counts and enqueue any newly evictable children.
        for dep in &entry.resource.dependencies {
            if let Some(child) = state.resident.get_mut(dep) {
                if child.dependents.remove(owned_path.as_str())
                    && child.is_evictable(budget, exempt_path)
                {
                    heap.push(make_victim(child));
                }
            }
        }
        let freed_bytes = entry.resource.resident_bytes;
        state.stats.evictions += 1;
        state.stats.evicted_bytes += freed_bytes as u64;
        evicted.push(EvictedResource {
            canonical_path: owned_path,
            uid: entry.resource.uid,
            priority: entry.priority,
            freed_bytes,
            last_access_seq: entry.last_access_seq,
        });
    }
    evicted
}

fn remove_resident_entry_locked(
    state: &mut LoaderState,
    canonical_path: &str,
) -> Option<EvictedResource> {
    let (owned_path, entry) = state.resident.remove_entry(canonical_path)?;
    state.total_resident_bytes = state
        .total_resident_bytes
        .saturating_sub(entry.resource.resident_bytes);

    // Release sub-resource DAG reference counts held by this parent.
    for dep in &entry.resource.dependencies {
        if let Some(child) = state.resident.get_mut(dep) {
            child.dependents.remove(canonical_path);
        }
    }

    Some(EvictedResource {
        canonical_path: owned_path,
        uid: entry.resource.uid,
        priority: entry.priority,
        freed_bytes: entry.resource.resident_bytes,
        last_access_seq: entry.last_access_seq,
    })
}

/// Fails an in-flight job and transitively fails any in-flight parent jobs waiting on it,
/// cleaning up all in-flight pins and returning wakers to invoke after releasing all locks.
fn fail_job_and_propagate_locked(
    state: &mut LoaderState,
    canonical_path: &str,
    expected_request_id: Option<u64>,
    err: ResourceLoadError,
) -> Vec<Waker> {
    let mut wakers = Vec::new();
    let mut stack = vec![(canonical_path.to_owned(), expected_request_id, err)];

    while let Some((path, req_filter, error)) = stack.pop() {
        if let Some(expected_id) = req_filter {
            let matches = state
                .in_flight
                .get(&path)
                .is_some_and(|j| j.request_id == expected_id);
            if !matches {
                continue;
            }
        }
        let Some(job) = state.in_flight.remove(&path) else {
            continue;
        };

        // Release in-flight dependency pins this job held on children.
        for dep in &job.dependencies {
            if let Some(child_job) = state.in_flight.get_mut(dep) {
                child_job.waiting_parents.remove(&path);
            }
            if let Some(child_res) = state.resident.get_mut(dep) {
                child_res.in_flight_dependents.remove(&path);
            }
        }

        // If a hot-reload failed, remove stale resident entry cleanly so status stays consistent.
        if job.is_hot_reload && state.resident.contains_key(&path) {
            let _ = remove_resident_entry_locked(state, &path);
        }

        if matches!(error, ResourceLoadError::DependencyCycle { .. }) {
            state.stats.cycle_rejections += 1;
        }
        state.stats.failed_loads += 1;
        state.failed.insert(path.clone(), error.clone());
        wakers.extend(job.slot.complete(Err(error.clone())));

        // Propagate failure to all in-flight parents waiting on this resource.
        for parent in job.waiting_parents {
            let parent_err = match &error {
                ResourceLoadError::DependencyCycle { .. } => error.clone(),
                other => ResourceLoadError::DependencyFailed {
                    path: parent.clone(),
                    dependency: path.clone(),
                    reason: other.to_string(),
                },
            };
            stack.push((parent, None, parent_err));
        }
    }

    let _ = evict_to_budget_locked(state, None);
    wakers
}

fn wake_all(wakers: Vec<Waker>) {
    for waker in wakers {
        waker.wake();
    }
}

fn worker_loop(core: Arc<LoaderCore>) {
    loop {
        let next_task = {
            let mut state = lock_unpoisoned(&core.state);
            loop {
                if state.shutdown {
                    return;
                }
                if let Some(item) = state.work_queue.pop() {
                    let valid = state
                        .in_flight
                        .get(&item.canonical_path)
                        .is_some_and(|job| {
                            job.request_id == item.request_id
                                && matches!(
                                    (item.kind, job.phase),
                                    (WorkKind::Parse, JobPhase::QueuedParse)
                                        | (WorkKind::Finalize, JobPhase::QueuedFinalize)
                                )
                        });
                    if !valid {
                        continue; // Discard stale heap entry from priority promotion or cancellation.
                    }
                    match item.kind {
                        WorkKind::Parse => {
                            let job = state
                                .in_flight
                                .get_mut(&item.canonical_path)
                                .expect("validated above");
                            job.phase = JobPhase::RunningParse;
                            break (item, job.type_hint.clone(), None);
                        }
                        WorkKind::Finalize => {
                            let (type_hint, bytes, stage, loader_idx) = {
                                let job = state
                                    .in_flight
                                    .get_mut(&item.canonical_path)
                                    .expect("validated above");
                                job.phase = JobPhase::RunningFinalize;
                                (
                                    job.type_hint.clone(),
                                    job.raw_bytes.take().unwrap_or_default(),
                                    job.parsed_stage.take(),
                                    job.loader_index,
                                )
                            };
                            let mut resolved_deps = BTreeMap::new();
                            let mut missing_dep = None;
                            if let Some(job) = state.in_flight.get(&item.canonical_path) {
                                for dep in &job.dependencies {
                                    if let Some(entry) = state.resident.get(dep) {
                                        resolved_deps
                                            .insert(dep.clone(), (*entry.resource).clone());
                                    } else {
                                        missing_dep = Some(dep.clone());
                                        break;
                                    }
                                }
                            }
                            break (
                                item,
                                type_hint,
                                Some((bytes, stage, loader_idx, resolved_deps, missing_dep)),
                            );
                        }
                    }
                }
                state = core
                    .queue_cv
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        };

        let (item, type_hint, finalize_ctx) = next_task;
        match item.kind {
            WorkKind::Parse => run_parse_task(&core, item, type_hint),
            WorkKind::Finalize => {
                if let Some((bytes, stage, loader_idx, resolved_deps, missing_dep)) = finalize_ctx {
                    run_finalize_task(
                        &core,
                        item,
                        bytes,
                        stage,
                        loader_idx,
                        resolved_deps,
                        missing_dep,
                    );
                }
            }
        }
    }
}

fn run_parse_task(core: &Arc<LoaderCore>, item: WorkItem, type_hint: Option<String>) {
    // 1. Read raw bytes & run Stage 1 decoder OUTSIDE all locks.
    let read_res = core.source.read_bytes(&item.canonical_path);
    let raw_bytes = match read_res {
        Ok(b) => b,
        Err(err) => {
            let wakers = {
                let mut state = lock_unpoisoned(&core.state);
                fail_job_and_propagate_locked(
                    &mut state,
                    &item.canonical_path,
                    Some(item.request_id),
                    err,
                )
            };
            wake_all(wakers);
            return;
        }
    };

    let content_hash = fnv1a_64(&raw_bytes);
    let (loader_idx, format_loader) =
        core.select_format_loader(&item.canonical_path, type_hint.as_deref());
    let parsed = match format_loader.parse_stage(&item.canonical_path, &raw_bytes) {
        Ok(stage) => stage,
        Err(err) => {
            let wakers = {
                let mut state = lock_unpoisoned(&core.state);
                fail_job_and_propagate_locked(
                    &mut state,
                    &item.canonical_path,
                    Some(item.request_id),
                    err,
                )
            };
            wake_all(wakers);
            return;
        }
    };

    // 2. Register dependencies, validate acyclic DAG, and dispatch child loads under `core.state`.
    let mut notify_workers = false;
    let wakers = {
        let mut state = lock_unpoisoned(&core.state);
        let still_current = state
            .in_flight
            .get(&item.canonical_path)
            .is_some_and(|j| j.request_id == item.request_id);
        if !still_current {
            return;
        }

        // Canonicalize & deduplicate dependencies while preserving deterministic order.
        let mut deps_with_uids: Vec<(String, ResourceUid)> =
            Vec::with_capacity(parsed.dependencies.len());
        for raw_dep in &parsed.dependencies {
            match state.uid_registry.resolve_canonical(raw_dep) {
                Ok((dep_path, dep_uid)) => {
                    if !deps_with_uids
                        .iter()
                        .any(|(existing, _)| existing == &dep_path)
                    {
                        deps_with_uids.push((dep_path, dep_uid));
                    }
                }
                Err(err) => {
                    let w = fail_job_and_propagate_locked(
                        &mut state,
                        &item.canonical_path,
                        Some(item.request_id),
                        err,
                    );
                    drop(state);
                    wake_all(w);
                    return;
                }
            }
        }

        // Cycle check BEFORE committing edges (catches self-cycles, transitive cycles, and concurrent races!).
        for (dep_path, _) in &deps_with_uids {
            if let Some(cycle) = state.detect_live_cycle(&item.canonical_path, dep_path) {
                let w = fail_job_and_propagate_locked(
                    &mut state,
                    &item.canonical_path,
                    Some(item.request_id),
                    ResourceLoadError::DependencyCycle { cycle },
                );
                drop(state);
                wake_all(w);
                return;
            }
        }

        let (parent_priority, parent_ticket) = state
            .in_flight
            .get(&item.canonical_path)
            .map(|j| (j.priority, j.ticket_seq))
            .unwrap_or((item.priority, item.ticket_seq));

        // Commit discovered dependencies and Stage 1 data onto the job.
        {
            let job = state
                .in_flight
                .get_mut(&item.canonical_path)
                .expect("validated above");
            job.raw_bytes = Some(raw_bytes);
            job.content_hash = Some(content_hash);
            job.dependencies = deps_with_uids.iter().map(|(p, _)| p.clone()).collect();
            job.parsed_stage = Some(parsed);
            job.loader_index = Some(loader_idx);
        }

        // Dispatch or pin every direct dependency.
        let mut pending = BTreeSet::new();
        for (dep_path, dep_uid) in deps_with_uids {
            if state.in_flight.contains_key(&dep_path) {
                // Already in-flight (including hot-reload in progress): link & promote priority!
                if let Some(dep_job) = state.in_flight.get_mut(&dep_path) {
                    dep_job.waiting_parents.insert(item.canonical_path.clone());
                }
                promote_priority_locked(&mut state, &dep_path, parent_priority);
                pending.insert(dep_path);
                notify_workers = true;
            } else if let Some(res_entry) = state.resident.get_mut(&dep_path) {
                // Already resident: pin against eviction while parent finishes Stage 2.
                res_entry
                    .in_flight_dependents
                    .insert(item.canonical_path.clone());
                if parent_priority > res_entry.priority {
                    res_entry.priority = parent_priority;
                }
            } else {
                // Not resident and not in-flight: enqueue child with inherited parent priority!
                let (_, pushed) = enqueue_or_dedup_locked(
                    &mut state,
                    dep_path.clone(),
                    dep_uid,
                    None,
                    parent_priority,
                    false,
                    false,
                );
                if pushed {
                    notify_workers = true;
                }
                if let Some(dep_job) = state.in_flight.get_mut(&dep_path) {
                    dep_job.waiting_parents.insert(item.canonical_path.clone());
                    pending.insert(dep_path);
                }
            }
        }

        let job = state
            .in_flight
            .get_mut(&item.canonical_path)
            .expect("validated above");
        if pending.is_empty() {
            job.phase = JobPhase::QueuedFinalize;
            state.work_queue.push(WorkItem {
                priority: parent_priority,
                ticket_seq: parent_ticket,
                kind: WorkKind::Finalize,
                canonical_path: item.canonical_path.clone(),
                request_id: item.request_id,
            });
            notify_workers = true;
        } else {
            job.pending_dependencies = pending;
            job.phase = JobPhase::WaitingDependencies;
        }
        Vec::new()
    };

    if notify_workers {
        core.queue_cv.notify_all();
    }
    wake_all(wakers);
}

fn run_finalize_task(
    core: &Arc<LoaderCore>,
    item: WorkItem,
    bytes: Vec<u8>,
    stage: Option<ParsedResourceStage>,
    loader_idx: Option<usize>,
    resolved_deps: BTreeMap<String, LoadedResourceView>,
    missing_dep: Option<String>,
) {
    if let Some(missing) = missing_dep {
        let wakers = {
            let mut state = lock_unpoisoned(&core.state);
            fail_job_and_propagate_locked(
                &mut state,
                &item.canonical_path,
                Some(item.request_id),
                ResourceLoadError::DependencyFailed {
                    path: item.canonical_path.clone(),
                    dependency: missing,
                    reason: "dependency missing before finalization".into(),
                },
            )
        };
        wake_all(wakers);
        return;
    }

    let Some(parsed_stage) = stage else {
        let wakers = {
            let mut state = lock_unpoisoned(&core.state);
            fail_job_and_propagate_locked(
                &mut state,
                &item.canonical_path,
                Some(item.request_id),
                ResourceLoadError::DecodeError {
                    path: item.canonical_path.clone(),
                    message: "missing parsed stage for finalization".into(),
                },
            )
        };
        wake_all(wakers);
        return;
    };

    let format_loader = loader_idx
        .and_then(|idx| core.loader_by_index(idx))
        .unwrap_or_else(|| core.select_format_loader(&item.canonical_path, None).1);

    // Run Stage 2 finalization OUTSIDE all locks.
    let finalized = match format_loader.finalize_stage(
        &item.canonical_path,
        &bytes,
        parsed_stage,
        &resolved_deps,
    ) {
        Ok(res) => res,
        Err(err) => {
            let wakers = {
                let mut state = lock_unpoisoned(&core.state);
                fail_job_and_propagate_locked(
                    &mut state,
                    &item.canonical_path,
                    Some(item.request_id),
                    err,
                )
            };
            wake_all(wakers);
            return;
        }
    };

    // Commit finalized resource to resident cache, update DAG refcounts, wake waiting parents,
    // and enforce ResidencyBudget.
    let mut notify_workers = false;
    let wakers = {
        let mut state = lock_unpoisoned(&core.state);
        let still_current = state
            .in_flight
            .get(&item.canonical_path)
            .is_some_and(|j| j.request_id == item.request_id);
        if !still_current {
            return;
        }

        let job = state
            .in_flight
            .remove(&item.canonical_path)
            .expect("checked above");
        let content_hash = job.content_hash.unwrap_or_else(|| fnv1a_64(&bytes));

        // Carry over prior generation/dependents/pin if hot-reloading an existing resident entry.
        let (generation, existing_dependents, existing_in_flight_dependents, existing_pinned) =
            if let Some(old_entry) = state.resident.remove(&item.canonical_path) {
                state.total_resident_bytes = state
                    .total_resident_bytes
                    .saturating_sub(old_entry.resource.resident_bytes);
                for old_dep in &old_entry.resource.dependencies {
                    if let Some(child) = state.resident.get_mut(old_dep) {
                        child.dependents.remove(&item.canonical_path);
                    }
                }
                (
                    old_entry.resource.generation + 1,
                    old_entry.dependents,
                    old_entry.in_flight_dependents,
                    old_entry.pinned,
                )
            } else {
                (1, BTreeSet::new(), BTreeSet::new(), false)
            };

        let instance_id = state.alloc_instance_id();
        let access_seq = state.tick_access_clock();

        let loaded = Arc::new(LoadedResource {
            canonical_path: job.canonical_path.clone(),
            uid: job.uid,
            type_hint: finalized.type_hint,
            content_hash,
            generation,
            resident_bytes: finalized.resident_bytes,
            dependencies: job.dependencies.clone(),
            payload: finalized.payload,
        });

        // Convert in-flight dependency pins on children into resident DAG dependent edges.
        for dep in &job.dependencies {
            if let Some(child) = state.resident.get_mut(dep) {
                child.in_flight_dependents.remove(&job.canonical_path);
                child.dependents.insert(job.canonical_path.clone());
            }
        }

        // Preserve any in-flight parents that were waiting on this resource as in-flight pins
        // until those parents themselves finish Stage 2.
        let mut in_flight_deps = existing_in_flight_dependents;
        for parent in &job.waiting_parents {
            in_flight_deps.insert(parent.clone());
        }

        state.total_resident_bytes += loaded.resident_bytes;
        state.resident.insert(
            job.canonical_path.clone(),
            ResidentEntry {
                instance_id,
                resource: Arc::clone(&loaded),
                priority: job.priority,
                last_access_seq: access_seq,
                external_refs: 0,
                dependents: existing_dependents,
                in_flight_dependents: in_flight_deps,
                pinned: existing_pinned,
            },
        );
        state.failed.remove(&job.canonical_path);
        state.stats.completed_loads += 1;
        if job.is_hot_reload {
            state.stats.hot_reloads += 1;
        }

        // Unblock any in-flight parent jobs waiting on this dependency.
        for parent_path in job.waiting_parents {
            let mut ready_item = None;
            if let Some(parent_job) = state.in_flight.get_mut(&parent_path) {
                parent_job.pending_dependencies.remove(&job.canonical_path);
                if parent_job.phase == JobPhase::WaitingDependencies
                    && parent_job.pending_dependencies.is_empty()
                {
                    parent_job.phase = JobPhase::QueuedFinalize;
                    ready_item = Some(WorkItem {
                        priority: parent_job.priority,
                        ticket_seq: parent_job.ticket_seq,
                        kind: WorkKind::Finalize,
                        canonical_path: parent_job.canonical_path.clone(),
                        request_id: parent_job.request_id,
                    });
                }
            }
            if let Some(work) = ready_item {
                state.work_queue.push(work);
                notify_workers = true;
            }
        }

        // Enforce deterministic byte-budget eviction, protecting the just-loaded resource
        // (and implicitly its dependencies via `dependents`) from immediate self-eviction.
        let _ = evict_to_budget_locked(&mut state, Some(&job.canonical_path));

        // Complete the deduplicated slot and collect wakers.
        job.slot.complete(Ok(CompletedSnapshot {
            resource: loaded,
            instance_id,
        }))
    };

    if notify_workers {
        core.queue_cv.notify_all();
    }
    wake_all(wakers);
}

// ============================================================================
// Worker Pool Owner & Public `ResourceLoader`
// ============================================================================

struct WorkerPoolOwner {
    core: Arc<LoaderCore>,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl WorkerPoolOwner {
    fn shutdown(&self) {
        let wakers = {
            let mut state = lock_unpoisoned(&self.core.state);
            if state.shutdown {
                Vec::new()
            } else {
                state.shutdown = true;
                let mut pending_wakers = Vec::new();
                let remaining = std::mem::take(&mut state.in_flight);
                for (_path, job) in remaining {
                    pending_wakers
                        .extend(job.slot.complete(Err(ResourceLoadError::LoaderShutDown)));
                }
                state.work_queue.clear();
                pending_wakers
            }
        };
        self.core.queue_cv.notify_all();
        wake_all(wakers);

        let handles = std::mem::take(&mut *lock_unpoisoned(&self.workers));
        for handle in handles {
            let _ = handle.join();
        }
    }
}

impl Drop for WorkerPoolOwner {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl fmt::Debug for WorkerPoolOwner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkerPoolOwner")
            .field("core", &self.core)
            .field("worker_count", &lock_unpoisoned(&self.workers).len())
            .finish()
    }
}

/// Multi-threaded, cycle-safe, dependency-DAG resource loader with deterministic
/// byte-budget residency eviction and content-hash hot-reload.
///
/// `Mirrors ResourceLoader (core/io/resource_loader.cpp)`.
#[derive(Clone, Debug)]
pub struct ResourceLoader {
    pool: Arc<WorkerPoolOwner>,
    default_priority: LoadPriority,
}

impl ResourceLoader {
    /// Creates a [`ResourceLoader`] backed by an empty in-memory source and default config.
    #[must_use]
    pub fn new() -> (Self, Arc<MemoryResourceSource>) {
        let mem = Arc::new(MemoryResourceSource::new());
        let source = Arc::clone(&mem) as Arc<dyn ResourceSource>;
        let loader = Self::with_config(source, ResourceLoaderConfig::default());
        (loader, mem)
    }

    /// Creates a [`ResourceLoader`] with a custom [`ResourceSource`] and default config.
    #[must_use]
    pub fn with_source(source: Arc<dyn ResourceSource>) -> Self {
        Self::with_config(source, ResourceLoaderConfig::default())
    }

    /// Creates a [`ResourceLoader`] with explicit [`ResourceSource`] and [`ResourceLoaderConfig`].
    #[must_use]
    pub fn with_config(source: Arc<dyn ResourceSource>, config: ResourceLoaderConfig) -> Self {
        let worker_count = config.worker_threads.max(1);
        let default_loaders: Vec<Arc<dyn ResourceFormatLoader>> = vec![
            Arc::new(FscnFormatLoader),
            Arc::new(GlbFormatLoader),
            Arc::new(BvhFormatLoader),
            Arc::new(JsonManifestFormatLoader),
            Arc::new(RawBytesFormatLoader),
        ];

        let core = Arc::new(LoaderCore {
            source,
            format_loaders: RwLock::new(default_loaders),
            state: Mutex::new(LoaderState::new(config.budget)),
            queue_cv: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(worker_count);
        for idx in 0..worker_count {
            let worker_core = Arc::clone(&core);
            let handle = thread::Builder::new()
                .name(format!("foreplay-res-loader-{idx}"))
                .spawn(move || worker_loop(worker_core))
                .expect("failed to spawn foreplay resource loader worker thread");
            workers.push(handle);
        }

        Self {
            pool: Arc::new(WorkerPoolOwner {
                core,
                workers: Mutex::new(workers),
            }),
            default_priority: config.default_priority,
        }
    }

    /// Registers a custom [`ResourceFormatLoader`] with higher precedence than built-in loaders.
    pub fn register_format_loader(&self, loader: Arc<dyn ResourceFormatLoader>) {
        write_unpoisoned(&self.pool.core.format_loaders).insert(0, loader);
    }

    /// Registers a bidirectional `uid://` <-> `res://` mapping in the loader's UID registry.
    pub fn register_uid(
        &self,
        uid_uri: &str,
        res_path: &str,
    ) -> Result<(String, String), ResourceLoadError> {
        lock_unpoisoned(&self.pool.core.state)
            .uid_registry
            .register(uid_uri, res_path)
    }

    /// Returns or creates a deterministic FNV-1a `uid://` URI for `res_path`.
    pub fn ensure_uid(&self, res_path: &str) -> Result<String, ResourceLoadError> {
        lock_unpoisoned(&self.pool.core.state)
            .uid_registry
            .ensure_uid(res_path)
    }

    /// Resolves any `uid://` or relative/`res://` input into its canonical `res://` path and [`ResourceUid`].
    pub fn resolve_canonical_path(
        &self,
        path_or_uid: &str,
    ) -> Result<(String, ResourceUid), ResourceLoadError> {
        lock_unpoisoned(&self.pool.core.state)
            .uid_registry
            .resolve_canonical(path_or_uid)
    }

    /// Returns a cloned snapshot of the bidirectional [`ResourceUidRegistry`].
    #[must_use]
    pub fn uid_registry_snapshot(&self) -> ResourceUidRegistry {
        lock_unpoisoned(&self.pool.core.state).uid_registry.clone()
    }

    /// Requests asynchronous background loading of `path_or_uid` at `priority`.
    ///
    /// Deduplicates by canonical `res://` path / `uid://` identity: concurrent requests
    /// return a shared [`ResourceLoadHandle`] (`Future` + blocking `wait`) and escalate
    /// priority transitively across pending dependencies when `priority` is higher.
    ///
    /// `Mirrors ResourceLoader::load_threaded_request (core/io/resource_loader.cpp)`.
    pub fn load_threaded_request(
        &self,
        path_or_uid: &str,
        priority: LoadPriority,
    ) -> Result<ResourceLoadHandle, ResourceLoadError> {
        self.load_threaded_request_with_hint(path_or_uid, None, priority)
    }

    /// Requests asynchronous background loading with an explicit `type_hint` and `priority`.
    ///
    /// `Mirrors ResourceLoader::load_threaded_request (core/io/resource_loader.cpp)`.
    pub fn load_threaded_request_with_hint(
        &self,
        path_or_uid: &str,
        type_hint: Option<&str>,
        priority: LoadPriority,
    ) -> Result<ResourceLoadHandle, ResourceLoadError> {
        let (slot, notify) = {
            let mut state = lock_unpoisoned(&self.pool.core.state);
            if state.shutdown {
                return Err(ResourceLoadError::LoaderShutDown);
            }
            let (canonical_path, uid) = state.uid_registry.resolve_canonical(path_or_uid)?;
            enqueue_or_dedup_locked(
                &mut state,
                canonical_path,
                uid,
                type_hint.map(ToOwned::to_owned),
                priority,
                false,
                true,
            )
        };

        if notify {
            self.pool.core.queue_cv.notify_all();
        }

        Ok(ResourceLoadHandle {
            core: Arc::clone(&self.pool.core),
            slot,
        })
    }

    /// Queries the status (and optional DAG-aware fractional progress in `[0.0, 1.0]`)
    /// of a resource load.
    ///
    /// `Mirrors ResourceLoader::load_threaded_get_status (core/io/resource_loader.cpp)`.
    #[must_use]
    pub fn load_threaded_get_status(
        &self,
        path_or_uid: &str,
        progress: Option<&mut f32>,
    ) -> ThreadLoadStatus {
        self.pool
            .core
            .load_threaded_get_status(path_or_uid, progress)
    }

    fn begin_get(
        &self,
        path_or_uid: &str,
    ) -> Result<Result<ResourceGuard, Arc<InFlightSlot>>, ResourceLoadError> {
        let mut state = lock_unpoisoned(&self.pool.core.state);
        let (canonical_path, _) = state.uid_registry.resolve_canonical(path_or_uid)?;
        if let Some(job) = state.in_flight.get(&canonical_path) {
            return Ok(Err(Arc::clone(&job.slot)));
        }
        if let Some(err) = state.failed.get(&canonical_path) {
            return Err(err.clone());
        }
        let tick = state.access_clock;
        if let Some(entry) = state.resident.get_mut(&canonical_path) {
            entry.external_refs += 1;
            entry.last_access_seq = tick;
            let guard = ResourceGuard {
                core: Arc::clone(&self.pool.core),
                resource: Arc::clone(&entry.resource),
                instance_id: entry.instance_id,
                attached: true,
            };
            let _ = state.tick_access_clock();
            return Ok(Ok(guard));
        }
        Err(ResourceLoadError::NotRequested(canonical_path))
    }

    /// Retrieves the loaded [`ResourceGuard`] for `path_or_uid`, blocking via `Condvar` if
    /// the requested load is currently in progress.
    ///
    /// `Mirrors ResourceLoader::load_threaded_get (core/io/resource_loader.cpp)`.
    pub fn load_threaded_get(&self, path_or_uid: &str) -> Result<ResourceGuard, ResourceLoadError> {
        match self.begin_get(path_or_uid)? {
            Ok(guard) => Ok(guard),
            Err(slot) => ResourceLoadHandle {
                core: Arc::clone(&self.pool.core),
                slot,
            }
            .wait(),
        }
    }

    /// Like [`Self::load_threaded_get`], but returns [`ResourceLoadError::Timeout`] if an
    /// in-flight load does not complete within `timeout`.
    pub fn load_threaded_get_timeout(
        &self,
        path_or_uid: &str,
        timeout: Duration,
    ) -> Result<ResourceGuard, ResourceLoadError> {
        match self.begin_get(path_or_uid)? {
            Ok(guard) => Ok(guard),
            Err(slot) => ResourceLoadHandle {
                core: Arc::clone(&self.pool.core),
                slot,
            }
            .wait_timeout(timeout),
        }
    }

    /// Non-blocking cache peek returning `Ok(Some(guard))` if resident, `Ok(None)` if not
    /// ready yet or unknown, or `Err(err)` if the last load failed.
    pub fn try_get_loaded(
        &self,
        path_or_uid: &str,
    ) -> Result<Option<ResourceGuard>, ResourceLoadError> {
        match self.begin_get(path_or_uid) {
            Ok(Ok(guard)) => Ok(Some(guard)),
            Ok(Err(_)) | Err(ResourceLoadError::NotRequested(_)) => Ok(None),
            Err(err) => Err(err),
        }
    }

    /// Convenience synchronous load (`load_threaded_request` + blocking `wait`).
    pub fn load_blocking(
        &self,
        path_or_uid: &str,
        priority: LoadPriority,
    ) -> Result<ResourceGuard, ResourceLoadError> {
        let handle = self.load_threaded_request(path_or_uid, priority)?;
        handle.wait()
    }

    /// Convenience request using the configured `default_priority`.
    pub fn request_default(
        &self,
        path_or_uid: &str,
    ) -> Result<ResourceLoadHandle, ResourceLoadError> {
        self.load_threaded_request(path_or_uid, self.default_priority)
    }

    /// Returns `true` if `path_or_uid` is currently resident in cache.
    #[must_use]
    pub fn has_cached(&self, path_or_uid: &str) -> bool {
        let state = lock_unpoisoned(&self.pool.core.state);
        let Ok((canonical_path, _)) = state.uid_registry.resolve_canonical(path_or_uid) else {
            return false;
        };
        state.resident.contains_key(&canonical_path)
    }

    /// Returns detailed external + DAG reference counts and eviction eligibility for a resident resource.
    #[must_use]
    pub fn ref_counts(&self, path_or_uid: &str) -> Option<ResourceRefCounts> {
        let state = lock_unpoisoned(&self.pool.core.state);
        let (canonical_path, _) = state.uid_registry.resolve_canonical(path_or_uid).ok()?;
        let entry = state.resident.get(&canonical_path)?;
        let external_refs = entry.external_refs;
        let dag_dependents = entry.dependents.len();
        let in_flight_dependents = entry.in_flight_dependents.len();
        let total_refs = external_refs + dag_dependents + in_flight_dependents;
        Some(ResourceRefCounts {
            external_refs,
            dag_dependents,
            in_flight_dependents,
            pinned: entry.pinned,
            total_refs,
            evictable: entry.is_evictable(state.budget, None),
        })
    }

    /// Returns direct dependencies of a resident resource.
    #[must_use]
    pub fn dependencies_of(&self, path_or_uid: &str) -> Vec<String> {
        let state = lock_unpoisoned(&self.pool.core.state);
        let Ok((canonical_path, _)) = state.uid_registry.resolve_canonical(path_or_uid) else {
            return Vec::new();
        };
        state
            .resident
            .get(&canonical_path)
            .map(|e| e.resource.dependencies.clone())
            .unwrap_or_default()
    }

    /// Returns direct resident parents depending on `path_or_uid` in deterministic sorted order.
    #[must_use]
    pub fn dependents_of(&self, path_or_uid: &str) -> Vec<String> {
        let state = lock_unpoisoned(&self.pool.core.state);
        let Ok((canonical_path, _)) = state.uid_registry.resolve_canonical(path_or_uid) else {
            return Vec::new();
        };
        state
            .resident
            .get(&canonical_path)
            .map(|e| e.dependents.iter().cloned().collect())
            .unwrap_or_default()
    }

    /// Computes the deterministic leaves-first topological load order of `root_path_or_uid`'s
    /// resident dependency subgraph.
    pub fn topological_order(
        &self,
        root_path_or_uid: &str,
    ) -> Result<Vec<String>, ResourceLoadError> {
        let state = lock_unpoisoned(&self.pool.core.state);
        let (canonical_path, _) = state.uid_registry.resolve_canonical(root_path_or_uid)?;
        if !state.resident.contains_key(&canonical_path) {
            return Err(ResourceLoadError::NotRequested(canonical_path));
        }
        let dag = state.build_resident_dag();
        dag.topological_subgraph(&canonical_path)
            .map_err(|cycle| ResourceLoadError::DependencyCycle { cycle })
    }

    /// Returns an immutable snapshot of the current resident [`DependencyDag`].
    #[must_use]
    pub fn dependency_dag_snapshot(&self) -> DependencyDag {
        lock_unpoisoned(&self.pool.core.state).build_resident_dag()
    }

    /// Explicitly pins a resident resource so [`ResidencyBudget`] will not evict it.
    pub fn pin(&self, path_or_uid: &str) -> Result<(), ResourceLoadError> {
        let mut state = lock_unpoisoned(&self.pool.core.state);
        let (canonical_path, _) = state.uid_registry.resolve_canonical(path_or_uid)?;
        let entry = state
            .resident
            .get_mut(&canonical_path)
            .ok_or(ResourceLoadError::NotRequested(canonical_path))?;
        entry.pinned = true;
        Ok(())
    }

    /// Removes an explicit manual pin and enforces [`ResidencyBudget`] if over budget.
    pub fn unpin(&self, path_or_uid: &str) -> Result<Vec<EvictedResource>, ResourceLoadError> {
        let mut state = lock_unpoisoned(&self.pool.core.state);
        let (canonical_path, _) = state.uid_registry.resolve_canonical(path_or_uid)?;
        let entry = state
            .resident
            .get_mut(&canonical_path)
            .ok_or(ResourceLoadError::NotRequested(canonical_path))?;
        entry.pinned = false;
        Ok(evict_to_budget_locked(&mut state, None))
    }

    /// Explicitly unloads an unreferenced resident resource (cascading nothing unless
    /// `evict_to_budget` is run afterwards). Fails with [`ResourceLoadError::ResourceInUse`]
    /// if any [`ResourceGuard`] or dependent parent references it.
    pub fn unload(&self, path_or_uid: &str) -> Result<bool, ResourceLoadError> {
        let mut state = lock_unpoisoned(&self.pool.core.state);
        let (canonical_path, _) = state.uid_registry.resolve_canonical(path_or_uid)?;
        let Some(entry) = state.resident.get(&canonical_path) else {
            return Ok(false);
        };
        if entry.external_refs > 0
            || !entry.dependents.is_empty()
            || !entry.in_flight_dependents.is_empty()
        {
            return Err(ResourceLoadError::ResourceInUse {
                path: canonical_path,
                external_refs: entry.external_refs,
                dependents: entry.dependents.len() + entry.in_flight_dependents.len(),
            });
        }
        Ok(remove_resident_entry_locked(&mut state, &canonical_path).is_some())
    }

    /// Returns the active [`ResidencyBudget`].
    #[must_use]
    pub fn residency_budget(&self) -> ResidencyBudget {
        lock_unpoisoned(&self.pool.core.state).budget
    }

    /// Updates [`ResidencyBudget`] and immediately runs deterministic eviction if over budget.
    pub fn set_residency_budget(&self, budget: ResidencyBudget) -> Vec<EvictedResource> {
        let mut state = lock_unpoisoned(&self.pool.core.state);
        state.budget = budget;
        state.stats.budget_max_bytes = budget.max_bytes;
        evict_to_budget_locked(&mut state, None)
    }

    /// Runs deterministic LRU/priority eviction to bring residency within the configured budget.
    pub fn evict_to_budget(&self) -> Vec<EvictedResource> {
        let mut state = lock_unpoisoned(&self.pool.core.state);
        evict_to_budget_locked(&mut state, None)
    }

    /// Current total resident bytes across all cached resources.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        lock_unpoisoned(&self.pool.core.state).total_resident_bytes
    }

    fn detect_changes_with_dag(&self) -> (Vec<HotReloadChange>, DependencyDag) {
        let (snapshot, dag) = {
            let state = lock_unpoisoned(&self.pool.core.state);
            let mut entries = Vec::with_capacity(state.resident.len());
            for e in state.resident.values() {
                entries.push((
                    e.resource.canonical_path.clone(),
                    e.resource.uid,
                    e.resource.content_hash,
                ));
            }
            (entries, state.build_resident_dag())
        };

        let mut changes = Vec::new();
        for (canonical_path, uid, old_hash) in snapshot {
            match self.pool.core.source.content_hash(&canonical_path) {
                Ok(new_hash) if new_hash != old_hash => changes.push(HotReloadChange {
                    affected_dependents: dag.transitive_dependents(&canonical_path),
                    canonical_path,
                    uid,
                    kind: HotReloadChangeKind::Modified { old_hash, new_hash },
                }),
                Err(ResourceLoadError::NotFound(_)) => changes.push(HotReloadChange {
                    affected_dependents: dag.transitive_dependents(&canonical_path),
                    canonical_path,
                    uid,
                    kind: HotReloadChangeKind::Removed,
                }),
                _ => {}
            }
        }
        (changes, dag)
    }

    /// Scans all resident resources against `ResourceSource::content_hash` to detect
    /// modified or removed assets and their affected transitive dependents.
    #[must_use]
    pub fn detect_changed_resources(&self) -> Vec<HotReloadChange> {
        self.detect_changes_with_dag().0
    }

    /// Scans for content-hash changes among resident resources and atomically schedules
    /// high-priority threaded reloads for all modified assets and their transitive dependents.
    pub fn poll_hot_reload(&self) -> Result<HotReloadReport, ResourceLoadError> {
        let (changes, dag) = self.detect_changes_with_dag();
        if changes.is_empty() {
            return Ok(HotReloadReport {
                changes: Vec::new(),
                reloaded_paths: Vec::new(),
                removed_paths: Vec::new(),
                handles: Vec::new(),
            });
        }

        let mut reload_targets = BTreeSet::new();
        let mut removed_paths = Vec::new();
        for change in &changes {
            match change.kind {
                HotReloadChangeKind::Modified { .. } => {
                    reload_targets.insert(change.canonical_path.clone());
                    for dep in &change.affected_dependents {
                        reload_targets.insert(dep.clone());
                    }
                }
                HotReloadChangeKind::Removed => {
                    removed_paths.push(change.canonical_path.clone());
                }
            }
        }

        // Order reload_targets leaves-first outside lock using the single already-built DAG.
        let topo = dag.topological_sort().unwrap_or_default();
        let mut ordered_targets = Vec::with_capacity(reload_targets.len());
        for node in topo {
            if reload_targets.remove(&node) {
                ordered_targets.push(node);
            }
        }
        ordered_targets.extend(reload_targets);

        let (handles, notify) = {
            let mut state = lock_unpoisoned(&self.pool.core.state);
            if state.shutdown {
                return Err(ResourceLoadError::LoaderShutDown);
            }

            let mut handles = Vec::with_capacity(ordered_targets.len());
            let mut any_notify = false;
            for path in &ordered_targets {
                let (uid, prio) = state
                    .resident
                    .get(path)
                    .map(|e| (e.resource.uid, e.priority.max(LoadPriority::High)))
                    .unwrap_or_else(|| (ResourceUid::from_path_fnv1a(path), LoadPriority::High));
                let (slot, pushed) =
                    enqueue_or_dedup_locked(&mut state, path.clone(), uid, None, prio, true, true);
                any_notify |= pushed;
                handles.push(ResourceLoadHandle {
                    core: Arc::clone(&self.pool.core),
                    slot,
                });
            }

            (handles, any_notify)
        };

        if notify {
            self.pool.core.queue_cv.notify_all();
        }

        Ok(HotReloadReport {
            changes,
            reloaded_paths: ordered_targets,
            removed_paths,
            handles,
        })
    }

    /// Returns a snapshot of loader metrics and residency usage.
    #[must_use]
    pub fn stats(&self) -> ResourceLoaderStats {
        let state = lock_unpoisoned(&self.pool.core.state);
        let mut s = state.stats;
        s.resident_count = state.resident.len();
        s.resident_bytes = state.total_resident_bytes;
        s.in_flight_count = state.in_flight.len();
        s.budget_max_bytes = state.budget.max_bytes;
        s
    }

    /// Stops all background worker threads cleanly and joins them.
    pub fn shutdown(&self) {
        self.pool.shutdown();
    }
}

// ============================================================================
// Unit & Multi-Threaded Stress Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mod_vfs::ModLayer;
    use foreplay_ir::{IrNode, NodeId};
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};
    use std::task::Wake;

    /// Custom test format loader that records parse/finalize counts, finalization order,
    /// and optionally blocks on a barrier for deterministic priority preemption tests.
    #[derive(Debug)]
    struct InstrumentedJsonLoader {
        parse_counts: Mutex<BTreeMap<String, usize>>,
        parse_order: Mutex<Vec<String>>,
        finalize_order: Mutex<Vec<String>>,
        read_delay: Option<Duration>,
        blocker_path: Option<String>,
        blocker_entered: Arc<Barrier>,
        blocker_release: Arc<Barrier>,
    }

    impl InstrumentedJsonLoader {
        fn new() -> Self {
            Self {
                parse_counts: Mutex::new(BTreeMap::new()),
                parse_order: Mutex::new(Vec::new()),
                finalize_order: Mutex::new(Vec::new()),
                read_delay: None,
                blocker_path: None,
                blocker_entered: Arc::new(Barrier::new(1)),
                blocker_release: Arc::new(Barrier::new(1)),
            }
        }

        fn with_delay(mut self, delay: Duration) -> Self {
            self.read_delay = Some(delay);
            self
        }

        fn with_blocker(
            mut self,
            path: &str,
            entered: Arc<Barrier>,
            release: Arc<Barrier>,
        ) -> Self {
            self.blocker_path = Some(path.to_owned());
            self.blocker_entered = entered;
            self.blocker_release = release;
            self
        }

        fn parse_count(&self, path: &str) -> usize {
            *lock_unpoisoned(&self.parse_counts).get(path).unwrap_or(&0)
        }

        fn parse_order_snapshot(&self) -> Vec<String> {
            lock_unpoisoned(&self.parse_order).clone()
        }

        fn finalize_order_snapshot(&self) -> Vec<String> {
            lock_unpoisoned(&self.finalize_order).clone()
        }
    }

    impl ResourceFormatLoader for InstrumentedJsonLoader {
        fn name(&self) -> &str {
            "InstrumentedJsonLoader"
        }

        fn recognizes(&self, canonical_path: &str, _type_hint: Option<&str>) -> bool {
            canonical_path.ends_with(".node.json")
        }

        fn parse_stage(
            &self,
            canonical_path: &str,
            bytes: &[u8],
        ) -> Result<ParsedResourceStage, ResourceLoadError> {
            if self.blocker_path.as_deref() == Some(canonical_path) {
                self.blocker_entered.wait();
                self.blocker_release.wait();
            }
            if let Some(delay) = self.read_delay {
                thread::sleep(delay);
            }
            *lock_unpoisoned(&self.parse_counts)
                .entry(canonical_path.to_owned())
                .or_insert(0) += 1;
            lock_unpoisoned(&self.parse_order).push(canonical_path.to_owned());

            JsonManifestFormatLoader.parse_stage(canonical_path, bytes)
        }

        fn finalize_stage(
            &self,
            canonical_path: &str,
            _bytes: &[u8],
            stage: ParsedResourceStage,
            resolved_deps: &BTreeMap<String, LoadedResourceView>,
        ) -> Result<FinalizedResource, ResourceLoadError> {
            lock_unpoisoned(&self.finalize_order).push(canonical_path.to_owned());

            // Assemble combined label including resolved dependency generations to prove
            // Stage 2 receives live finalized dependencies (and refreshes on hot-reload!).
            let mut dep_summary = BTreeMap::new();
            for (dep_path, view) in resolved_deps {
                let dep_label = view
                    .payload
                    .downcast_ref::<String>()
                    .cloned()
                    .unwrap_or_else(|| format!("gen:{}", view.generation));
                dep_summary.insert(
                    dep_path.clone(),
                    format!("{dep_label}@g{}", view.generation),
                );
            }
            let own_tag = stage
                .payload
                .as_ref()
                .and_then(ResourcePayload::as_json)
                .and_then(|v| v.get("tag"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or("node")
                .to_owned();

            let assembled = if dep_summary.is_empty() {
                own_tag
            } else {
                let parts: Vec<String> = dep_summary
                    .iter()
                    .map(|(k, v)| format!("{k}=>{v}"))
                    .collect();
                format!("{own_tag}[{}]", parts.join(","))
            };

            Ok(FinalizedResource {
                payload: ResourcePayload::custom(assembled),
                resident_bytes: stage.resident_bytes,
                type_hint: "InstrumentedNode".to_owned(),
            })
        }
    }

    fn node_json(tag: &str, deps: &[&str], resident_bytes: usize) -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({
            "tag": tag,
            "dependencies": deps,
            "resident_bytes": resident_bytes,
        }))
        .expect("valid json")
    }

    struct FlagWaker {
        woken: AtomicBool,
        wake_count: AtomicUsize,
    }

    impl Wake for FlagWaker {
        fn wake(self: Arc<Self>) {
            self.woken.store(true, AtomicOrdering::SeqCst);
            self.wake_count.fetch_add(1, AtomicOrdering::SeqCst);
        }
    }

    #[test]
    fn uid_registry_bidirectional_cache_roundtrip_and_canonical_dedup() {
        let (loader, mem) = ResourceLoader::new();
        mem.insert("res://models/hero.json", node_json("hero", &[], 256))
            .unwrap();

        let uid = loader.ensure_uid("models\\./hero.json").unwrap();
        assert!(uid.starts_with("uid://"));

        // Serialize and restore UID cache text (Godot 4 `.godot/uid_cache.txt` format).
        let snap = loader.uid_registry_snapshot();
        let cache_text = snap.save_cache_text();
        assert!(cache_text.contains("res://models/hero.json:::uid://"));

        let mut restored = ResourceUidRegistry::new();
        let count = restored.load_cache_text(&cache_text).unwrap();
        assert_eq!(count, 1);
        assert_eq!(restored.resolve_path(&uid), Some("res://models/hero.json"));

        // Request via path, relative alias, and uid:// must deduplicate identically.
        let h1 = loader
            .load_threaded_request("res://models/hero.json", LoadPriority::Normal)
            .unwrap();
        let h2 = loader
            .load_threaded_request("models/./hero.json", LoadPriority::Normal)
            .unwrap();
        let h3 = loader
            .load_threaded_request(&uid, LoadPriority::High)
            .unwrap();

        let g1 = h1.wait().unwrap();
        let g2 = h2.wait().unwrap();
        let g3 = h3.wait().unwrap();

        assert_eq!(g1.canonical_path, "res://models/hero.json");
        assert_eq!(g1.uid, g2.uid);
        assert_eq!(g2.uid, g3.uid);
        assert_eq!(
            loader.load_threaded_get_status(&uid, None),
            ThreadLoadStatus::Loaded(1.0)
        );
        assert_eq!(loader.stats().completed_loads, 1);
    }

    #[test]
    fn diamond_dependencies_load_once_in_topological_order_and_refcount_accurately() {
        let mem = Arc::new(MemoryResourceSource::new());
        // Diamond DAG:
        //        root
        //       /    \
        //     left   right
        //       \    /
        //        leaf
        mem.insert(
            "res://dag/root.node.json",
            node_json(
                "root",
                &["res://dag/left.node.json", "res://dag/right.node.json"],
                100,
            ),
        )
        .unwrap();
        mem.insert(
            "res://dag/left.node.json",
            node_json("left", &["res://dag/leaf.node.json"], 100),
        )
        .unwrap();
        mem.insert(
            "res://dag/right.node.json",
            node_json("right", &["res://dag/leaf.node.json"], 100),
        )
        .unwrap();
        mem.insert("res://dag/leaf.node.json", node_json("leaf", &[], 100))
            .unwrap();

        // Even with worker_threads = 1, two-stage DAG scheduling must NEVER deadlock!
        let loader = ResourceLoader::with_config(
            Arc::clone(&mem) as Arc<dyn ResourceSource>,
            ResourceLoaderConfig {
                worker_threads: 1,
                budget: ResidencyBudget::unlimited(),
                default_priority: LoadPriority::Normal,
            },
        );
        let instrumented = Arc::new(InstrumentedJsonLoader::new());
        loader.register_format_loader(Arc::clone(&instrumented) as Arc<dyn ResourceFormatLoader>);

        let handle = loader
            .load_threaded_request("res://dag/root.node.json", LoadPriority::High)
            .unwrap();
        let root_guard = handle.wait().unwrap();

        let mut progress = 0.0f32;
        assert_eq!(
            loader.load_threaded_get_status("res://dag/root.node.json", Some(&mut progress)),
            ThreadLoadStatus::Loaded(1.0)
        );
        assert_eq!(progress, 1.0);

        // Shared diamond leaf must be parsed and finalized EXACTLY ONCE.
        assert_eq!(instrumented.parse_count("res://dag/leaf.node.json"), 1);
        assert_eq!(instrumented.parse_count("res://dag/left.node.json"), 1);
        assert_eq!(instrumented.parse_count("res://dag/right.node.json"), 1);
        assert_eq!(instrumented.parse_count("res://dag/root.node.json"), 1);

        // Finalization order must strictly obey topological order: leaf < {left, right} < root.
        let order = instrumented.finalize_order_snapshot();
        assert_eq!(order.len(), 4);
        let pos = |p: &str| order.iter().position(|x| x == p).unwrap();
        assert!(pos("res://dag/leaf.node.json") < pos("res://dag/left.node.json"));
        assert!(pos("res://dag/leaf.node.json") < pos("res://dag/right.node.json"));
        assert!(pos("res://dag/left.node.json") < pos("res://dag/root.node.json"));
        assert!(pos("res://dag/right.node.json") < pos("res://dag/root.node.json"));

        // Verify topological_order API matches deterministic leaves-first ordering.
        assert_eq!(
            loader
                .topological_order("res://dag/root.node.json")
                .unwrap(),
            vec![
                "res://dag/leaf.node.json",
                "res://dag/left.node.json",
                "res://dag/right.node.json",
                "res://dag/root.node.json",
            ]
        );

        // Verify exact sub-resource reference counts across the diamond.
        let leaf_refs = loader.ref_counts("res://dag/leaf.node.json").unwrap();
        assert_eq!(leaf_refs.external_refs, 0);
        assert_eq!(leaf_refs.dag_dependents, 2); // left + right
        assert!(!leaf_refs.evictable);

        let root_refs = loader.ref_counts("res://dag/root.node.json").unwrap();
        assert_eq!(root_refs.external_refs, 1);
        assert_eq!(root_refs.dag_dependents, 0);
        assert!(!root_refs.evictable);

        // Stage 2 assembled payload saw finalized dependencies.
        let assembled = root_guard.payload.downcast_ref::<String>().unwrap();
        assert!(
            assembled
                .contains("res://dag/left.node.json=>left[res://dag/leaf.node.json=>leaf@g1]@g1")
        );
        assert!(
            assembled
                .contains("res://dag/right.node.json=>right[res://dag/leaf.node.json=>leaf@g1]@g1")
        );

        drop(root_guard);
        assert!(
            loader
                .ref_counts("res://dag/root.node.json")
                .unwrap()
                .evictable
        );
        // Leaf is still referenced by resident left & right until parents are evicted/unloaded.
        assert!(
            !loader
                .ref_counts("res://dag/leaf.node.json")
                .unwrap()
                .evictable
        );
    }

    #[test]
    fn cycle_rejection_reports_explicit_error_path_including_concurrent_races() {
        let mem = Arc::new(MemoryResourceSource::new());
        // 1. Self-cycle: self -> self
        mem.insert(
            "res://cyc/self.json",
            node_json("self", &["res://cyc/self.json"], 64),
        )
        .unwrap();

        // 2. 3-hop cycle: entry -> a -> b -> c -> a
        mem.insert(
            "res://cyc/entry.json",
            node_json("entry", &["res://cyc/a.json"], 64),
        )
        .unwrap();
        mem.insert(
            "res://cyc/a.json",
            node_json("a", &["res://cyc/b.json"], 64),
        )
        .unwrap();
        mem.insert(
            "res://cyc/b.json",
            node_json("b", &["res://cyc/c.json"], 64),
        )
        .unwrap();
        mem.insert(
            "res://cyc/c.json",
            node_json("c", &["res://cyc/a.json"], 64),
        )
        .unwrap();

        // 3. Simultaneous 2-node race cycle: race_x <-> race_y
        mem.insert(
            "res://cyc/race_x.node.json",
            node_json("x", &["res://cyc/race_y.node.json"], 64),
        )
        .unwrap();
        mem.insert(
            "res://cyc/race_y.node.json",
            node_json("y", &["res://cyc/race_x.node.json"], 64),
        )
        .unwrap();

        let loader = ResourceLoader::with_config(
            Arc::clone(&mem) as Arc<dyn ResourceSource>,
            ResourceLoaderConfig {
                worker_threads: 4,
                budget: ResidencyBudget::unlimited(),
                default_priority: LoadPriority::Normal,
            },
        );
        loader.register_format_loader(Arc::new(
            InstrumentedJsonLoader::new().with_delay(Duration::from_millis(5)),
        ));

        // Self-cycle check
        let err_self = loader
            .load_blocking("res://cyc/self.json", LoadPriority::High)
            .unwrap_err();
        assert_eq!(
            err_self,
            ResourceLoadError::DependencyCycle {
                cycle: vec![
                    "res://cyc/self.json".to_owned(),
                    "res://cyc/self.json".to_owned(),
                ]
            }
        );
        assert_eq!(
            loader.load_threaded_get_status("res://cyc/self.json", None),
            ThreadLoadStatus::Failed
        );

        // 3-hop cycle check
        let err_chain = loader
            .load_blocking("res://cyc/entry.json", LoadPriority::High)
            .unwrap_err();
        match err_chain {
            ResourceLoadError::DependencyCycle { cycle } => {
                assert_eq!(
                    cycle.first(),
                    cycle.last(),
                    "cycle must be closed: {cycle:?}"
                );
                assert_eq!(
                    cycle.len(),
                    4,
                    "expected 3-node closed cycle, got {cycle:?}"
                );
                assert!(cycle.contains(&"res://cyc/a.json".to_owned()));
                assert!(cycle.contains(&"res://cyc/b.json".to_owned()));
                assert!(cycle.contains(&"res://cyc/c.json".to_owned()));
            }
            other => panic!("expected DependencyCycle, got {other:?}"),
        }

        // Concurrent opposite-end cycle race (must never deadlock, both sides fail with DependencyCycle!)
        let barrier = Arc::new(Barrier::new(2));
        let l1 = loader.clone();
        let b1 = Arc::clone(&barrier);
        let t1 = thread::spawn(move || {
            b1.wait();
            l1.load_threaded_request("res://cyc/race_x.node.json", LoadPriority::Critical)
                .unwrap()
                .wait_timeout(Duration::from_secs(3))
        });
        let l2 = loader.clone();
        let b2 = Arc::clone(&barrier);
        let t2 = thread::spawn(move || {
            b2.wait();
            l2.load_threaded_request("res://cyc/race_y.node.json", LoadPriority::Critical)
                .unwrap()
                .wait_timeout(Duration::from_secs(3))
        });

        let r1 = t1.join().unwrap();
        let r2 = t2.join().unwrap();
        assert!(
            matches!(r1, Err(ResourceLoadError::DependencyCycle { ref cycle }) if cycle.len() == 3),
            "expected 2-node closed cycle on race_x, got {r1:?}"
        );
        assert!(
            matches!(r2, Err(ResourceLoadError::DependencyCycle { ref cycle }) if cycle.len() == 3),
            "expected 2-node closed cycle on race_y, got {r2:?}"
        );
        assert!(loader.stats().cycle_rejections >= 2);
    }

    #[test]
    fn concurrent_duplicate_requests_stress_deduplicate_to_single_load() {
        let mem = Arc::new(MemoryResourceSource::new());
        mem.insert(
            "res://stress/shared_leaf.node.json",
            node_json("leaf", &[], 512),
        )
        .unwrap();
        mem.insert(
            "res://stress/shared_root.node.json",
            node_json("root", &["res://stress/shared_leaf.node.json"], 512),
        )
        .unwrap();

        let loader = ResourceLoader::with_config(
            Arc::clone(&mem) as Arc<dyn ResourceSource>,
            ResourceLoaderConfig {
                worker_threads: 4,
                budget: ResidencyBudget::unlimited(),
                default_priority: LoadPriority::Normal,
            },
        );
        let instrumented =
            Arc::new(InstrumentedJsonLoader::new().with_delay(Duration::from_millis(25)));
        loader.register_format_loader(Arc::clone(&instrumented) as Arc<dyn ResourceFormatLoader>);

        let uid = loader
            .ensure_uid("res://stress/shared_root.node.json")
            .unwrap();
        let threads = 24usize;
        let start_barrier = Arc::new(Barrier::new(threads));

        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let l = loader.clone();
            let b = Arc::clone(&start_barrier);
            let uid_clone = uid.clone();
            handles.push(thread::spawn(move || {
                let alias = match tid % 3 {
                    0 => "res://stress/shared_root.node.json".to_owned(),
                    1 => "stress/./shared_root.node.json".to_owned(),
                    _ => uid_clone,
                };
                let prio = match tid % 4 {
                    0 => LoadPriority::Background,
                    1 => LoadPriority::Normal,
                    2 => LoadPriority::High,
                    _ => LoadPriority::Critical,
                };
                b.wait();
                let handle = l.load_threaded_request(&alias, prio).unwrap();
                let req_id = handle.request_id();
                let guard = handle.wait_timeout(Duration::from_secs(5)).unwrap();
                (req_id, guard.canonical_path.clone(), guard.generation)
            }));
        }

        let results: Vec<(u64, String, u64)> =
            handles.into_iter().map(|h| h.join().unwrap()).collect();
        for (_, path, gen_num) in &results {
            assert_eq!(path, "res://stress/shared_root.node.json");
            assert_eq!(*gen_num, 1);
        }

        // Across 24 simultaneous threads using 3 path/UID aliases, each node must parse ONCE!
        assert_eq!(
            instrumented.parse_count("res://stress/shared_root.node.json"),
            1
        );
        assert_eq!(
            instrumented.parse_count("res://stress/shared_leaf.node.json"),
            1
        );
        let stats = loader.stats();
        assert_eq!(stats.completed_loads, 2);
        assert!(stats.deduplicated_requests + stats.cache_hits >= (threads - 1) as u64);
    }

    #[test]
    fn priority_preemption_and_dynamic_escalation_execute_critical_first() {
        let mem = Arc::new(MemoryResourceSource::new());
        mem.insert(
            "res://prio/blocker.node.json",
            node_json("blocker", &[], 64),
        )
        .unwrap();
        mem.insert("res://prio/bg1.node.json", node_json("bg1", &[], 64))
            .unwrap();
        mem.insert(
            "res://prio/bg_promoted.node.json",
            node_json("bg_promoted", &[], 64),
        )
        .unwrap();
        mem.insert("res://prio/normal.node.json", node_json("normal", &[], 64))
            .unwrap();
        mem.insert("res://prio/high.node.json", node_json("high", &[], 64))
            .unwrap();
        mem.insert(
            "res://prio/critical.node.json",
            node_json("critical", &[], 64),
        )
        .unwrap();

        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let loader = ResourceLoader::with_config(
            Arc::clone(&mem) as Arc<dyn ResourceSource>,
            ResourceLoaderConfig {
                worker_threads: 1, // Single worker guarantees exact deterministic queue order!
                budget: ResidencyBudget::unlimited(),
                default_priority: LoadPriority::Normal,
            },
        );
        let instrumented = Arc::new(InstrumentedJsonLoader::new().with_blocker(
            "res://prio/blocker.node.json",
            Arc::clone(&entered),
            Arc::clone(&release),
        ));
        loader.register_format_loader(Arc::clone(&instrumented) as Arc<dyn ResourceFormatLoader>);

        // 1. Occupy the single worker with `blocker` and wait until it is inside Stage 1.
        let h_blocker = loader
            .load_threaded_request("res://prio/blocker.node.json", LoadPriority::Background)
            .unwrap();
        entered.wait();

        // 2. While worker is blocked, submit lower priorities first, then higher priorities,
        //    and promote `bg_promoted` from Background -> Critical!
        let h_bg1 = loader
            .load_threaded_request("res://prio/bg1.node.json", LoadPriority::Background)
            .unwrap();
        let h_promoted_bg = loader
            .load_threaded_request("res://prio/bg_promoted.node.json", LoadPriority::Background)
            .unwrap();
        let h_normal = loader
            .load_threaded_request("res://prio/normal.node.json", LoadPriority::Normal)
            .unwrap();
        let h_high = loader
            .load_threaded_request("res://prio/high.node.json", LoadPriority::High)
            .unwrap();
        let h_critical = loader
            .load_threaded_request("res://prio/critical.node.json", LoadPriority::Critical)
            .unwrap();

        // Deduplicated promotion upgrades `bg_promoted` to Critical with its earlier ticket_seq!
        let h_promoted_crit = loader
            .load_threaded_request("res://prio/bg_promoted.node.json", LoadPriority::Critical)
            .unwrap();
        assert_eq!(h_promoted_bg.request_id(), h_promoted_crit.request_id());

        // 3. Release blocker and wait for all queued tasks to complete.
        release.wait();
        for h in [
            h_blocker,
            h_bg1,
            h_promoted_crit,
            h_normal,
            h_high,
            h_critical,
        ] {
            h.wait_timeout(Duration::from_secs(3)).unwrap();
        }

        // Parse order: blocker ran first, then Critical (promoted ticket < fresh critical)
        // -> High -> Normal -> Background!
        assert_eq!(
            instrumented.parse_order_snapshot(),
            vec![
                "res://prio/blocker.node.json",
                "res://prio/bg_promoted.node.json",
                "res://prio/critical.node.json",
                "res://prio/high.node.json",
                "res://prio/normal.node.json",
                "res://prio/bg1.node.json",
            ]
        );

        // Finalize order proves true cross-stage priority preemption:
        // higher-priority jobs preempted `blocker`'s Background Stage 2 finalization,
        // and then `blocker` (earlier Background ticket) finalized before `bg1`!
        let order = instrumented.finalize_order_snapshot();
        assert_eq!(
            order,
            vec![
                "res://prio/bg_promoted.node.json",
                "res://prio/critical.node.json",
                "res://prio/high.node.json",
                "res://prio/normal.node.json",
                "res://prio/blocker.node.json",
                "res://prio/bg1.node.json",
            ]
        );
    }

    #[test]
    fn byte_budget_deterministic_lru_priority_and_cascading_subresource_eviction() {
        let mem = Arc::new(MemoryResourceSource::new());
        // `bg_parent` (300 B) -> `bg_child` (400 B) = 700 B total
        mem.insert("res://evict/bg_child.json", node_json("bg_child", &[], 400))
            .unwrap();
        mem.insert(
            "res://evict/bg_parent.json",
            node_json("bg_parent", &["res://evict/bg_child.json"], 300),
        )
        .unwrap();
        // `high_keep` (300 B, High)
        mem.insert(
            "res://evict/high_keep.json",
            node_json("high_keep", &[], 300),
        )
        .unwrap();
        // `new_normal` (500 B, Normal)
        mem.insert(
            "res://evict/new_normal.json",
            node_json("new_normal", &[], 500),
        )
        .unwrap();

        let budget = ResidencyBudget::new(1000).with_policy(EvictionPolicy::PriorityThenLru);
        let loader = ResourceLoader::with_config(
            Arc::clone(&mem) as Arc<dyn ResourceSource>,
            ResourceLoaderConfig {
                worker_threads: 2,
                budget,
                default_priority: LoadPriority::Normal,
            },
        );

        // Load bg_parent (+ bg_child = 700 B) and high_keep (300 B) -> 1000 B exact budget.
        let g_parent = loader
            .load_blocking("res://evict/bg_parent.json", LoadPriority::Background)
            .unwrap();
        let g_high = loader
            .load_blocking("res://evict/high_keep.json", LoadPriority::High)
            .unwrap();
        assert_eq!(loader.resident_bytes(), 1000);

        // While g_parent is held, bg_child is protected by bg_parent's DAG refcount.
        // Drop both guards so eviction can choose strictly by (Priority, LRU).
        drop(g_parent);
        drop(g_high);

        // Loading new_normal (500 B) pushes total to 1500 B > 1000 B:
        // Must evict `bg_parent` (Background, 300 B), which drops `bg_child`'s DAG refcount to 0,
        // allowing `bg_child` (Background, 400 B) to cascade-evict in the same pass!
        // `high_keep` (High, 300 B) + `new_normal` (Normal, 500 B) = 800 B <= 1000 B remain resident!
        let _g_new = loader
            .load_blocking("res://evict/new_normal.json", LoadPriority::Normal)
            .unwrap();

        assert_eq!(loader.resident_bytes(), 800);
        assert!(!loader.has_cached("res://evict/bg_parent.json"));
        assert!(!loader.has_cached("res://evict/bg_child.json"));
        assert!(loader.has_cached("res://evict/high_keep.json"));
        assert!(loader.has_cached("res://evict/new_normal.json"));
        assert_eq!(
            loader.load_threaded_get_status("res://evict/bg_parent.json", None),
            ThreadLoadStatus::InvalidResource
        );

        // Now test StrictLru tie-breaking & guard drop auto-eviction:
        drop(_g_new);
        let evicted = loader
            .set_residency_budget(ResidencyBudget::new(500).with_policy(EvictionPolicy::StrictLru));
        // `high_keep` was accessed earlier than `new_normal`, so StrictLru evicts `high_keep` first!
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].canonical_path, "res://evict/high_keep.json");
        assert_eq!(loader.resident_bytes(), 500);
        assert!(loader.has_cached("res://evict/new_normal.json"));

        // Verify live ResourceGuard blocks eviction until dropped, then auto-evicts on drop!
        let pinned_guard = loader
            .load_threaded_get("res://evict/new_normal.json")
            .unwrap();
        let none_evicted = loader.set_residency_budget(ResidencyBudget::new(100));
        assert!(none_evicted.is_empty());
        assert_eq!(loader.resident_bytes(), 500);

        drop(pinned_guard);
        assert_eq!(loader.resident_bytes(), 0);
        assert!(!loader.has_cached("res://evict/new_normal.json"));
    }

    #[test]
    fn content_hash_hot_reload_propagates_to_transitive_dependents() {
        let mem = Arc::new(MemoryResourceSource::new());
        mem.insert("res://hot/leaf.node.json", node_json("leaf_v1", &[], 128))
            .unwrap();
        mem.insert(
            "res://hot/parent.node.json",
            node_json("parent", &["res://hot/leaf.node.json"], 128),
        )
        .unwrap();

        let loader = ResourceLoader::with_config(
            Arc::clone(&mem) as Arc<dyn ResourceSource>,
            ResourceLoaderConfig {
                worker_threads: 2,
                budget: ResidencyBudget::unlimited(),
                default_priority: LoadPriority::Normal,
            },
        );
        loader.register_format_loader(Arc::new(InstrumentedJsonLoader::new()));

        let old_parent = loader
            .load_blocking("res://hot/parent.node.json", LoadPriority::Normal)
            .unwrap();
        assert_eq!(old_parent.generation, 1);
        assert_eq!(
            old_parent.payload.downcast_ref::<String>().unwrap(),
            "parent[res://hot/leaf.node.json=>leaf_v1@g1]"
        );

        // No changes yet -> poll is a clean no-op.
        assert!(loader.detect_changed_resources().is_empty());
        assert!(loader.poll_hot_reload().unwrap().is_empty());

        // Mutate leaf content (changing FNV-1a content hash).
        mem.insert("res://hot/leaf.node.json", node_json("leaf_v2", &[], 256))
            .unwrap();

        let changes = loader.detect_changed_resources();
        assert_eq!(changes.len(), 1);
        assert_eq!(changes[0].canonical_path, "res://hot/leaf.node.json");
        assert_eq!(
            changes[0].affected_dependents,
            vec!["res://hot/parent.node.json".to_owned()]
        );

        let report = loader.poll_hot_reload().unwrap();
        assert_eq!(
            report.reloaded_paths,
            vec![
                "res://hot/leaf.node.json".to_owned(),
                "res://hot/parent.node.json".to_owned(),
            ]
        );
        report.wait_all().unwrap();

        // Existing `old_parent` guard stays safely immutable at generation 1, while
        // `load_threaded_get` serves generation 2 rebuilt against `leaf_v2@g2`!
        assert_eq!(old_parent.generation, 1);
        let new_parent = loader
            .load_threaded_get("res://hot/parent.node.json")
            .unwrap();
        assert_eq!(new_parent.generation, 2);
        assert_eq!(
            new_parent.payload.downcast_ref::<String>().unwrap(),
            "parent[res://hot/leaf.node.json=>leaf_v2@g2]"
        );
        assert_eq!(loader.resident_bytes(), 256 + 128);
        assert_eq!(loader.stats().hot_reloads, 2);

        // Dropping old_parent must NOT corrupt generation 2's external_refs!
        drop(old_parent);
        assert_eq!(
            loader
                .ref_counts("res://hot/parent.node.json")
                .unwrap()
                .external_refs,
            1
        );
        drop(new_parent);
        assert_eq!(
            loader
                .ref_counts("res://hot/parent.node.json")
                .unwrap()
                .external_refs,
            0
        );
    }

    #[test]
    fn fscn_scenes_mod_overlay_vfs_and_future_waker_integration() {
        let mut base = ModLayer::new("base");
        let mut child_scene = IrScene::new("PropsPrefab");
        child_scene.nodes.insert(
            NodeId::new(1, 1).unwrap(),
            IrNode {
                id: NodeId::new(1, 1).unwrap(),
                name: "PropRoot".into(),
                class_name: "Node3D".into(),
                parent: None,
                instance_scene: None,
                properties: BTreeMap::from([(
                    "albedo_tex".into(),
                    IrValue::ResourcePath("res://tex/brick.bin".into()),
                )]),
                groups: vec![],
            },
        );

        let mut root_scene = IrScene::new("MainLevel");
        root_scene.nodes.insert(
            NodeId::new(1, 1).unwrap(),
            IrNode {
                id: NodeId::new(1, 1).unwrap(),
                name: "LevelRoot".into(),
                class_name: "Node3D".into(),
                parent: None,
                instance_scene: Some("res://prefabs/props.fscn".into()),
                properties: BTreeMap::new(),
                groups: vec![],
            },
        );

        base.insert_file(
            "res://levels/main.fscn",
            root_scene.to_fscn_string().into_bytes(),
        )
        .unwrap();
        base.insert_file(
            "res://prefabs/props.fscn",
            child_scene.to_fscn_string().into_bytes(),
        )
        .unwrap();
        base.insert_file("res://tex/brick.bin", vec![0xAA; 64])
            .unwrap();

        let vfs = Arc::new(RwLock::new(ModOverlayVfs::from_layers([base]).unwrap()));
        let loader =
            ResourceLoader::with_source(Arc::new(ModOverlayResourceSource::new(Arc::clone(&vfs))));

        // Poll `ResourceLoadHandle` directly as a standard `std::future::Future` with a real `Waker`!
        let mut handle = loader
            .load_threaded_request("res://levels/main.fscn", LoadPriority::High)
            .unwrap();
        let flag_waker = Arc::new(FlagWaker {
            woken: AtomicBool::new(false),
            wake_count: AtomicUsize::new(0),
        });
        let waker = Waker::from(Arc::clone(&flag_waker));
        let mut cx = Context::from_waker(&waker);

        let guard = loop {
            match Pin::new(&mut handle).poll(&mut cx) {
                Poll::Ready(res) => break res.unwrap(),
                Poll::Pending => {
                    // Yield until worker completes and wakes our Future waker.
                    thread::sleep(Duration::from_millis(1));
                }
            }
        };

        assert_eq!(guard.payload.as_scene().unwrap().name, "MainLevel");
        assert_eq!(
            loader.topological_order("res://levels/main.fscn").unwrap(),
            vec![
                "res://tex/brick.bin",
                "res://prefabs/props.fscn",
                "res://levels/main.fscn",
            ]
        );

        // Apply a higher-priority mod overriding `brick.bin` -> hot-reload picks up new hash!
        {
            let mut vfs_guard = write_unpoisoned(&vfs);
            let mut mod_layer = ModLayer::new("hd_textures");
            mod_layer
                .insert_file("res://tex/brick.bin", vec![0xFF; 128])
                .unwrap();
            vfs_guard.push_layer(mod_layer).unwrap();
        }

        let report = loader.poll_hot_reload().unwrap();
        assert!(
            report
                .reloaded_paths
                .contains(&"res://tex/brick.bin".to_owned())
        );
        report.wait_all().unwrap();
        let reloaded_tex = loader.load_threaded_get("res://tex/brick.bin").unwrap();
        assert_eq!(reloaded_tex.generation, 2);
        assert_eq!(reloaded_tex.payload.as_bytes().unwrap(), &[0xFF; 128]);
    }

    #[test]
    fn multithreaded_stress_random_dags_and_tight_byte_budget() {
        let mem = Arc::new(MemoryResourceSource::new());
        // 16 leaves, 16 mid nodes (each depending on 2 leaves), 8 roots (each depending on 2 mids).
        for i in 0..16 {
            mem.insert(
                &format!("res://grid/leaf_{i:02}.json"),
                node_json(&format!("leaf_{i}"), &[], 200),
            )
            .unwrap();
        }
        for i in 0..16 {
            let d0 = format!("res://grid/leaf_{:02}.json", i);
            let d1 = format!("res://grid/leaf_{:02}.json", (i + 1) % 16);
            mem.insert(
                &format!("res://grid/mid_{i:02}.json"),
                node_json(&format!("mid_{i}"), &[&d0, &d1], 200),
            )
            .unwrap();
        }
        for i in 0..8 {
            let d0 = format!("res://grid/mid_{:02}.json", i * 2);
            let d1 = format!("res://grid/mid_{:02}.json", (i * 2 + 1) % 16);
            mem.insert(
                &format!("res://grid/root_{i:02}.json"),
                node_json(&format!("root_{i}"), &[&d0, &d1], 200),
            )
            .unwrap();
        }

        // Tight budget (2,400 bytes) forces continuous concurrent loading + cascading eviction!
        let loader = ResourceLoader::with_config(
            Arc::clone(&mem) as Arc<dyn ResourceSource>,
            ResourceLoaderConfig {
                worker_threads: 4,
                budget: ResidencyBudget::new(2_400),
                default_priority: LoadPriority::Normal,
            },
        );

        let worker_threads = 8usize;
        let barrier = Arc::new(Barrier::new(worker_threads));
        let mut joins = Vec::with_capacity(worker_threads);
        for tid in 0..worker_threads {
            let l = loader.clone();
            let b = Arc::clone(&barrier);
            joins.push(thread::spawn(move || {
                b.wait();
                for iter in 0..12 {
                    let root_idx = (tid + iter) % 8;
                    let prio = match (tid + iter) % 4 {
                        0 => LoadPriority::Background,
                        1 => LoadPriority::Normal,
                        2 => LoadPriority::High,
                        _ => LoadPriority::Critical,
                    };
                    let path = format!("res://grid/root_{root_idx:02}.json");
                    let guard = l
                        .load_threaded_request(&path, prio)
                        .unwrap()
                        .wait_timeout(Duration::from_secs(5))
                        .unwrap();
                    assert_eq!(guard.canonical_path, path);
                    assert_eq!(guard.dependencies.len(), 2);
                    // Release guard so budget eviction can reclaim unreferenced subgraphs.
                    drop(guard);
                }
            }));
        }

        for j in joins {
            j.join().unwrap();
        }

        // After all guards are dropped, final eviction brings resident bytes strictly <= budget!
        let _ = loader.evict_to_budget();
        assert!(
            loader.resident_bytes() <= 2_400,
            "expected resident bytes <= 2400, got {}",
            loader.resident_bytes()
        );
        let stats = loader.stats();
        assert_eq!(stats.failed_loads, 0);
        assert!(
            stats.evictions > 0,
            "expected budget evictions under tight 2400B cap"
        );
    }

    #[test]
    fn watermarks_critical_protection_pinning_unload_and_failure_propagation() {
        let mem = Arc::new(MemoryResourceSource::new());
        mem.insert("res://wm/crit.json", node_json("crit", &[], 400))
            .unwrap();
        mem.insert("res://wm/norm1.json", node_json("norm1", &[], 300))
            .unwrap();
        mem.insert("res://wm/norm2.json", node_json("norm2", &[], 300))
            .unwrap();
        mem.insert("res://wm/norm3.json", node_json("norm3", &[], 250))
            .unwrap();
        mem.insert(
            "res://wm/broken_parent.json",
            node_json("bp", &["res://wm/missing_leaf.json"], 100),
        )
        .unwrap();

        // High-water 900B -> triggers eviction down to low-water 500B; Critical is protected!
        let budget = ResidencyBudget::with_watermarks(1000, 900, 500).with_evict_critical(false);
        let loader = ResourceLoader::with_config(
            Arc::clone(&mem) as Arc<dyn ResourceSource>,
            ResourceLoaderConfig {
                worker_threads: 2,
                budget,
                default_priority: LoadPriority::Normal,
            },
        );

        let g_crit = loader
            .load_blocking("res://wm/crit.json", LoadPriority::Critical)
            .unwrap();
        let g_norm1 = loader
            .load_blocking("res://wm/norm1.json", LoadPriority::Normal)
            .unwrap();
        drop(g_crit);
        drop(g_norm1);
        assert_eq!(loader.resident_bytes(), 700); // Below high-water (900)

        // Pin norm1 explicitly so even when over high-water, norm1 is protected.
        loader.pin("res://wm/norm1.json").unwrap();
        let g_norm2 = loader
            .load_blocking("res://wm/norm2.json", LoadPriority::Normal)
            .unwrap();
        assert_eq!(loader.resident_bytes(), 1000); // All 3 protected (crit=no_evict, norm1=pinned, norm2=guarded)

        // Explicit unload rejects pinned/guarded resource while live.
        assert!(matches!(
            loader.unload("res://wm/norm2.json"),
            Err(ResourceLoadError::ResourceInUse {
                external_refs: 1,
                ..
            })
        ));

        // Dropping norm2 guard brings it eligible; total 1000 > 900 so eviction reclaims norm2 down to 700,
        // still respecting pinned norm1 and protected crit!
        drop(g_norm2);
        assert!(!loader.has_cached("res://wm/norm2.json"));
        assert!(loader.has_cached("res://wm/norm1.json"));
        assert!(loader.has_cached("res://wm/crit.json"));

        // Unpinning norm1 at 700B (<= high_water 900B) does NOT thrash thanks to hysteresis!
        let evicted = loader.unpin("res://wm/norm1.json").unwrap();
        assert!(evicted.is_empty());
        assert_eq!(loader.resident_bytes(), 700);

        // Loading norm3 (250B) pushes total to 950B (> high_water 900B) -> evicts unpinned norm1 (300B)
        // while keeping protected crit (400B) and guarded norm3 (250B)!
        let g_norm3 = loader
            .load_blocking("res://wm/norm3.json", LoadPriority::Normal)
            .unwrap();
        assert!(!loader.has_cached("res://wm/norm1.json"));
        assert!(loader.has_cached("res://wm/crit.json"));
        assert!(loader.has_cached("res://wm/norm3.json"));
        assert_eq!(loader.resident_bytes(), 650);

        // Dropping norm3 and lowering high_water below 650B evicts norm3 down to <= low_water (500B),
        // while Critical remains protected (`evict_critical = false`)!
        drop(g_norm3);
        let evicted_after = loader.set_residency_budget(
            ResidencyBudget::with_watermarks(1000, 600, 500).with_evict_critical(false),
        );
        assert_eq!(evicted_after.len(), 1);
        assert_eq!(evicted_after[0].canonical_path, "res://wm/norm3.json");
        assert_eq!(loader.resident_bytes(), 400);
        assert!(loader.has_cached("res://wm/crit.json"));

        // Missing dependency failure propagates cleanly to parent.
        let err = loader
            .load_blocking("res://wm/broken_parent.json", LoadPriority::High)
            .unwrap_err();
        assert!(
            matches!(
                err,
                ResourceLoadError::DependencyFailed {
                    ref path,
                    ref dependency,
                    ..
                } if path == "res://wm/broken_parent.json"
                    && dependency == "res://wm/missing_leaf.json"
            ),
            "unexpected error: {err:?}"
        );
        assert_eq!(
            loader.load_threaded_get_status("res://wm/broken_parent.json", None),
            ThreadLoadStatus::Failed
        );

        // Path traversal & foreign scheme rejected cleanly.
        assert!(matches!(
            loader.load_threaded_request("res://../secret.json", LoadPriority::Normal),
            Err(ResourceLoadError::InvalidPath(_))
        ));
        assert!(matches!(
            loader.load_threaded_request("http://example.com/a.json", LoadPriority::Normal),
            Err(ResourceLoadError::InvalidPath(_))
        ));
        assert!(matches!(
            loader.load_threaded_request("uid://00000000deadbeef", LoadPriority::Normal),
            Err(ResourceLoadError::UnresolvedUid(_))
        ));
    }

    #[test]
    fn dag_progress_reports_in_progress_fractional_status_and_bvh_builtin_loads() {
        let mem = Arc::new(MemoryResourceSource::new());
        mem.insert("res://prog/slow_leaf.node.json", node_json("slow", &[], 64))
            .unwrap();
        mem.insert("res://prog/fast_leaf.node.json", node_json("fast", &[], 64))
            .unwrap();
        mem.insert(
            "res://prog/root.node.json",
            node_json(
                "root",
                &[
                    "res://prog/slow_leaf.node.json",
                    "res://prog/fast_leaf.node.json",
                ],
                64,
            ),
        )
        .unwrap();

        let sample_bvh = "\
HIERARCHY
ROOT Hips
{
    OFFSET 0.0 0.0 0.0
    CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
    End Site
    {
        OFFSET 0.0 10.0 0.0
    }
}
MOTION
Frames: 2
Frame Time: 0.033333
0.0 1.0 0.0 0.0 0.0 0.0
0.0 1.1 0.0 5.0 0.0 0.0
";
        mem.insert("res://anim/idle.bvh", sample_bvh.as_bytes().to_vec())
            .unwrap();

        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let loader = ResourceLoader::with_config(
            Arc::clone(&mem) as Arc<dyn ResourceSource>,
            ResourceLoaderConfig {
                worker_threads: 2,
                budget: ResidencyBudget::unlimited(),
                default_priority: LoadPriority::Normal,
            },
        );
        let instrumented = Arc::new(InstrumentedJsonLoader::new().with_blocker(
            "res://prog/slow_leaf.node.json",
            Arc::clone(&entered),
            Arc::clone(&release),
        ));
        loader.register_format_loader(Arc::clone(&instrumented) as Arc<dyn ResourceFormatLoader>);

        assert_eq!(
            loader.load_threaded_get_status("res://prog/root.node.json", None),
            ThreadLoadStatus::InvalidResource
        );

        let handle = loader
            .load_threaded_request("res://prog/root.node.json", LoadPriority::High)
            .unwrap();
        entered.wait();

        let mut mid_progress = 0.0f32;
        let status =
            loader.load_threaded_get_status("res://prog/root.node.json", Some(&mut mid_progress));
        assert_eq!(status, ThreadLoadStatus::InProgress);
        assert!(
            mid_progress > 0.0 && mid_progress < 1.0,
            "expected fractional DAG progress in (0, 1), got {mid_progress}"
        );
        assert!(
            loader
                .try_get_loaded("res://prog/root.node.json")
                .unwrap()
                .is_none()
        );

        release.wait();
        let _root = handle.wait_timeout(Duration::from_secs(3)).unwrap();
        let mut final_progress = 0.0f32;
        assert_eq!(
            loader.load_threaded_get_status("res://prog/root.node.json", Some(&mut final_progress)),
            ThreadLoadStatus::Loaded(1.0)
        );
        assert_eq!(final_progress, 1.0);

        // Built-in BVH decoder test + LayeredResourceSource fallback check
        let bvh_guard = loader
            .load_blocking("res://anim/idle.bvh", LoadPriority::Normal)
            .unwrap();
        let clip = bvh_guard.payload.as_bvh().expect("decoded bvh");
        assert_eq!(clip.frames.len(), 2);
        assert_eq!(clip.joints.len(), 1);
    }

    #[test]
    fn dependency_dag_standalone_validation_and_topological_sort() {
        let mut dag = DependencyDag::new();
        dag.add_edge("res://app", "res://ui");
        dag.add_edge("res://app", "res://audio");
        dag.add_edge("res://ui", "res://font");
        dag.add_edge("res://audio", "res://font");
        assert_eq!(dag.node_count(), 4);
        assert_eq!(dag.edge_count(), 4);
        assert!(dag.validate_acyclic().is_ok());
        assert_eq!(
            dag.topological_sort().unwrap(),
            vec!["res://font", "res://audio", "res://ui", "res://app"]
        );
        assert_eq!(
            dag.detect_cycle_for_edge("res://font", "res://app"),
            Some(vec![
                "res://font".to_owned(),
                "res://app".to_owned(),
                "res://audio".to_owned(),
                "res://font".to_owned(),
            ])
        );
    }

    fn build_evict_state(n: usize, policy: EvictionPolicy) -> LoaderState {
        let budget = ResidencyBudget::with_watermarks(100, 100, 0).with_policy(policy);
        let mut state = LoaderState::new(budget);
        let prios = [
            LoadPriority::Background,
            LoadPriority::Normal,
            LoadPriority::High,
        ];
        // Build parent -> child chains of length 4 plus duplicate dep edges to stress DAG unlocking.
        for i in 0..n {
            let path = format!("res://ev/{i:05}.bin");
            let mut deps = Vec::new();
            let mut dependents = BTreeSet::new();
            if i % 4 != 3 && i + 1 < n {
                deps.push(format!("res://ev/{:05}.bin", i + 1));
                if i % 8 == 0 {
                    // Deliberate duplicate dep edge: must never cause duplicate eviction.
                    deps.push(format!("res://ev/{:05}.bin", i + 1));
                }
            }
            if i % 4 != 0 {
                dependents.insert(format!("res://ev/{:05}.bin", i - 1));
            }
            state.total_resident_bytes += 1024;
            state.resident.insert(
                path.clone(),
                ResidentEntry {
                    instance_id: i as u64 + 1,
                    resource: Arc::new(LoadedResource {
                        canonical_path: path.clone(),
                        uid: ResourceUid::from_path_fnv1a(&path),
                        type_hint: "bin".to_owned(),
                        content_hash: i as u64,
                        generation: 1,
                        resident_bytes: 1024,
                        dependencies: deps,
                        payload: ResourcePayload::Bytes(Arc::from(&[][..])),
                    }),
                    priority: prios[(i * 7 + (i / 4) * 3) % prios.len()],
                    last_access_seq: ((i * 2654435761usize) % n.max(1)) as u64,
                    external_refs: 0,
                    dependents,
                    in_flight_dependents: BTreeSet::new(),
                    pinned: false,
                },
            );
        }
        state
    }

    fn evict_reference_scan_locked(
        state: &mut LoaderState,
        exempt_path: Option<&str>,
    ) -> Vec<EvictedResource> {
        let budget = state.budget;
        if state.total_resident_bytes <= budget.high_water_bytes {
            return Vec::new();
        }
        let mut evicted = Vec::new();
        let mut victim_key = String::with_capacity(64);
        while state.total_resident_bytes > budget.low_water_bytes {
            victim_key.clear();
            if let Some(victim) = state
                .resident
                .values()
                .filter(|entry| entry.is_evictable(budget, exempt_path))
                .min_by(|a, b| match budget.policy {
                    EvictionPolicy::PriorityThenLru => a
                        .priority
                        .cmp(&b.priority)
                        .then_with(|| a.last_access_seq.cmp(&b.last_access_seq))
                        .then_with(|| a.resource.canonical_path.cmp(&b.resource.canonical_path)),
                    EvictionPolicy::StrictLru => a
                        .last_access_seq
                        .cmp(&b.last_access_seq)
                        .then_with(|| a.priority.cmp(&b.priority))
                        .then_with(|| a.resource.canonical_path.cmp(&b.resource.canonical_path)),
                })
            {
                victim_key.push_str(&victim.resource.canonical_path);
            }
            if victim_key.is_empty() {
                break;
            }
            let Some(ev) = remove_resident_entry_locked(state, &victim_key) else {
                break;
            };
            state.stats.evictions += 1;
            state.stats.evicted_bytes += ev.freed_bytes as u64;
            evicted.push(ev);
        }
        evicted
    }

    #[test]
    fn evict_heap_matches_reference_scan_with_dag_cascades() {
        for policy in [EvictionPolicy::PriorityThenLru, EvictionPolicy::StrictLru] {
            let mut s_ref = build_evict_state(240, policy);
            let mut s_opt = build_evict_state(240, policy);
            let r = evict_reference_scan_locked(&mut s_ref, Some("res://ev/00004.bin"));
            let o = evict_to_budget_locked(&mut s_opt, Some("res://ev/00004.bin"));
            assert_eq!(r.len(), o.len(), "policy={policy:?}");
            assert_eq!(
                r.iter().map(|e| &e.canonical_path).collect::<Vec<_>>(),
                o.iter().map(|e| &e.canonical_path).collect::<Vec<_>>(),
                "exact eviction order mismatch for policy={policy:?}"
            );
            assert_eq!(s_ref.stats.evictions, s_opt.stats.evictions);
            assert_eq!(s_ref.stats.evicted_bytes, s_opt.stats.evicted_bytes);
            assert_eq!(s_ref.total_resident_bytes, s_opt.total_resident_bytes);
        }
    }
}
