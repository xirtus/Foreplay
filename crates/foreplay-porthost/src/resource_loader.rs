//! Godot-Parity UID Registry & Multi-Threaded `ResourceLoader`.
//!
//! Mirrors Godot 4's `ResourceUID` (`core/io/resource_uid.cpp`) and
//! `ResourceLoader` (`core/io/resource_loader.cpp`). Provides bidirectional
//! `uid://...` <-> `res://...` table resolution, `.godot/uid_cache.txt` serialization,
//! and asynchronous multi-threaded loading with deduplicated cache for `.tscn`, `.tres`,
//! `.fscn`, and `.glb` payloads.

use crate::gltf_import::{GlbImportedBundle, import_glb_bytes_to_ir};
use crate::tres::{TresFile, parse_tres};
use crate::tscn::parse_tscn_to_ir;
use foreplay_ir::IrScene;
use std::collections::{BTreeMap, VecDeque};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use thiserror::Error;

/// Hard upper bound on background worker threads spawned per [`ThreadedResourceLoader`].
pub const MAX_LOADER_WORKERS: usize = 8;

/// Generates a deterministic 64-bit FNV-1a UID string for a given `res://` path.
pub fn generate_fnv1a_uid(res_path: &str) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in res_path.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("uid://{:016x}", hash)
}

/// Bidirectional UID registry mirroring Godot 4's `ResourceUID`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UidRegistry {
    uid_to_path: BTreeMap<String, String>,
    path_to_uid: BTreeMap<String, String>,
}

impl UidRegistry {
    /// Creates an empty UID registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Generates a deterministic FNV-1a UID for a `res://` path.
    pub fn generate_uid(&self, res_path: &str) -> String {
        generate_fnv1a_uid(res_path)
    }

    /// Registers a bidirectional mapping between `uid` and `res_path`.
    pub fn register(&mut self, uid: impl Into<String>, res_path: impl Into<String>) {
        let u = uid.into();
        let p = res_path.into();

        // If path was registered under another UID, remove it
        if let Some(old_uid) = self.path_to_uid.get(&p) {
            self.uid_to_path.remove(old_uid);
        }
        // If UID was pointing to another path, remove it
        if let Some(old_path) = self.uid_to_path.get(&u) {
            self.path_to_uid.remove(old_path);
        }

        self.path_to_uid.insert(p.clone(), u.clone());
        self.uid_to_path.insert(u, p);
    }

    /// Returns the existing UID for `res_path`, or creates and registers a new FNV-1a UID.
    pub fn ensure_uid(&mut self, res_path: &str) -> String {
        if let Some(uid) = self.path_to_uid.get(res_path) {
            return uid.clone();
        }
        let uid = self.generate_uid(res_path);
        self.register(uid.clone(), res_path);
        uid
    }

    /// Resolves a `uid://...` URI to its target `res://` path.
    pub fn get_path(&self, uid: &str) -> Option<&str> {
        self.uid_to_path.get(uid).map(String::as_str)
    }

    /// Resolves a `res://` path to its corresponding `uid://...` URI.
    pub fn get_uid(&self, res_path: &str) -> Option<&str> {
        self.path_to_uid.get(res_path).map(String::as_str)
    }

    /// Removes a mapping by `res_path`.
    pub fn remove_path(&mut self, res_path: &str) -> Option<String> {
        if let Some(uid) = self.path_to_uid.remove(res_path) {
            self.uid_to_path.remove(&uid);
            Some(uid)
        } else {
            None
        }
    }

    /// Removes a mapping by `uid`.
    pub fn remove_uid(&mut self, uid: &str) -> Option<String> {
        if let Some(path) = self.uid_to_path.remove(uid) {
            self.path_to_uid.remove(&path);
            Some(path)
        } else {
            None
        }
    }

    /// Number of registered entries.
    pub fn len(&self) -> usize {
        self.uid_to_path.len()
    }

    /// True if registry contains zero mappings.
    pub fn is_empty(&self) -> bool {
        self.uid_to_path.is_empty()
    }

    /// Loads mappings from Godot 4's `.godot/uid_cache.txt` text format.
    pub fn load_cache_text(&mut self, text: &str) {
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with(';') {
                continue;
            }

            // Godot 4 format: res://path/to/res:::uid://...
            if let Some((path, uid)) = trimmed.split_once(":::") {
                let p = path.trim();
                let u = uid.trim();
                if !p.is_empty() && !u.is_empty() {
                    self.register(u, p);
                }
            } else if let Some((first, second)) = trimmed.split_once(char::is_whitespace) {
                // Alternative whitespace-delimited formats
                let first = first.trim();
                let second = second.trim();
                if first.starts_with("uid://") {
                    self.register(first, second);
                } else if second.starts_with("uid://") {
                    self.register(second, first);
                }
            }
        }
    }

    /// Serializes mappings to Godot 4's `.godot/uid_cache.txt` text format (sorted deterministically).
    pub fn save_cache_text(&self) -> String {
        let mut out = String::new();
        for (path, uid) in &self.path_to_uid {
            out.push_str(&format!("{path}:::{uid}\n"));
        }
        out
    }
}

/// Status of an asynchronous resource load operation (Mirrors Godot 4's `ResourceLoader::ThreadLoadStatus`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ThreadLoadStatus {
    InvalidResource = 0,
    ThreadLoadInProgress = 1,
    ThreadLoadFailed = 2,
    ThreadLoadLoaded = 3,
}

/// Polymorphic container for all resource types loaded by `ThreadedResourceLoader`.
#[derive(Clone, Debug, PartialEq)]
pub enum LoadedResource {
    Scene(IrScene),
    Tres(TresFile),
    Glb(GlbImportedBundle),
    Raw(Vec<u8>),
}

impl LoadedResource {
    /// Returns a reference to the `IrScene` if this resource is a Scene or GLB.
    pub fn as_scene(&self) -> Option<&IrScene> {
        match self {
            Self::Scene(s) => Some(s),
            Self::Glb(b) => Some(&b.scene),
            _ => None,
        }
    }

    /// Returns a reference to the `TresFile` if this resource is a `.tres` file.
    pub fn as_tres(&self) -> Option<&TresFile> {
        match self {
            Self::Tres(t) => Some(t),
            _ => None,
        }
    }

    /// Returns a reference to the `GlbImportedBundle` if this resource is a GLB.
    pub fn as_glb(&self) -> Option<&GlbImportedBundle> {
        match self {
            Self::Glb(b) => Some(b),
            _ => None,
        }
    }

    /// Returns a reference to the raw bytes if this resource is binary data.
    pub fn as_raw(&self) -> Option<&[u8]> {
        match self {
            Self::Raw(r) => Some(r),
            _ => None,
        }
    }
}

/// Errors returned by `ThreadedResourceLoader`.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ResourceLoaderError {
    #[error("resource not found: {0}")]
    NotFound(String),
    #[error("resource load still in progress: {0}")]
    StillInProgress(String),
    #[error("resource load failed for '{path}': {error}")]
    LoadFailed { path: String, error: String },
    #[error("resource load was not requested: {0}")]
    NotRequested(String),
    #[error("unresolved UID URI: {0}")]
    UnresolvedUid(String),
    #[error("decode/parse error: {0}")]
    ParseError(String),
    #[error("timeout waiting for resource: {0}")]
    Timeout(String),
}

#[derive(Debug, Default)]
struct LoaderState {
    cache: BTreeMap<String, Arc<LoadedResource>>,
    status: BTreeMap<String, ThreadLoadStatus>,
    errors: BTreeMap<String, String>,
    in_flight_aliases: BTreeMap<String, Vec<String>>,
}

#[derive(Debug, Default)]
struct WorkQueue {
    jobs: VecDeque<String>,
    shutdown: bool,
}

#[derive(Debug)]
struct LoaderCore {
    uid_registry: Mutex<UidRegistry>,
    virtual_files: Mutex<BTreeMap<String, Vec<u8>>>,
    project_root: Mutex<Option<PathBuf>>,
    state: Mutex<LoaderState>,
    state_cvar: Condvar,
    queue: Mutex<WorkQueue>,
    queue_cvar: Condvar,
    dispatched_jobs: AtomicUsize,
}

#[derive(Debug)]
struct WorkerPool {
    core: Arc<LoaderCore>,
    max_workers: usize,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl WorkerPool {
    fn new(core: Arc<LoaderCore>, max_workers: usize) -> Self {
        Self {
            core,
            max_workers: max_workers.clamp(1, MAX_LOADER_WORKERS),
            workers: Mutex::new(Vec::new()),
        }
    }

    fn enqueue(&self, resolved_path: String) {
        let pending_jobs = {
            let mut queue = lock_unpoisoned(&self.core.queue);
            if queue.shutdown {
                return;
            }
            queue.jobs.push_back(resolved_path);
            let len = queue.jobs.len();
            self.core.queue_cvar.notify_one();
            len
        };

        // Lazily grow the fixed pool up to `max_workers` (<= MAX_LOADER_WORKERS = 8).
        let mut workers = lock_unpoisoned(&self.workers);
        let desired = pending_jobs.min(self.max_workers);
        while workers.len() < desired || workers.is_empty() {
            if workers.len() >= self.max_workers {
                break;
            }
            let worker_idx = workers.len();
            let core = self.core.clone();
            let handle = std::thread::Builder::new()
                .name(format!("porthost-loader-{worker_idx}"))
                .spawn(move || worker_loop(&core))
                .expect("spawn bounded resource loader worker");
            workers.push(handle);
        }
    }

    fn active_worker_count(&self) -> usize {
        lock_unpoisoned(&self.workers).len()
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        {
            let mut queue = lock_unpoisoned(&self.core.queue);
            queue.shutdown = true;
            self.core.queue_cvar.notify_all();
        }
        let handles: Vec<JoinHandle<()>> = {
            let mut workers = lock_unpoisoned(&self.workers);
            std::mem::take(&mut *workers)
        };
        for handle in handles {
            let _ = handle.join();
        }
    }
}

fn worker_loop(core: &Arc<LoaderCore>) {
    loop {
        let target_path = {
            let mut queue = lock_unpoisoned(&core.queue);
            loop {
                if let Some(job) = queue.jobs.pop_front() {
                    break job;
                }
                if queue.shutdown {
                    return;
                }
                queue = core
                    .queue_cvar
                    .wait(queue)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        };

        let result = load_resource_bytes(core, &target_path);

        let mut state = lock_unpoisoned(&core.state);
        let aliases = state
            .in_flight_aliases
            .remove(&target_path)
            .unwrap_or_default();
        match result {
            Ok(loaded) => {
                let arc = Arc::new(loaded);
                state.cache.insert(target_path.clone(), arc.clone());
                state.errors.remove(&target_path);
                state
                    .status
                    .insert(target_path.clone(), ThreadLoadStatus::ThreadLoadLoaded);
                for alias in aliases {
                    state.cache.insert(alias.clone(), arc.clone());
                    state.errors.remove(&alias);
                    state
                        .status
                        .insert(alias, ThreadLoadStatus::ThreadLoadLoaded);
                }
            }
            Err(err) => {
                let err_str = err.to_string();
                state.errors.insert(target_path.clone(), err_str.clone());
                state
                    .status
                    .insert(target_path.clone(), ThreadLoadStatus::ThreadLoadFailed);
                for alias in aliases {
                    state.errors.insert(alias.clone(), err_str.clone());
                    state
                        .status
                        .insert(alias, ThreadLoadStatus::ThreadLoadFailed);
                }
            }
        }
        core.state_cvar.notify_all();
    }
}

#[derive(Debug)]
struct LoaderInner {
    core: Arc<LoaderCore>,
    pool: WorkerPool,
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Multi-threaded, deduplicating resource loader mirroring Godot 4's `ResourceLoader`.
///
/// Uses a bounded worker pool (`<= 8` threads), deduplicates concurrent alias loads by
/// canonical `resolved_path`, signals completion via `Condvar`, and enforces strict root
/// confinement against arbitrary host filesystem reads.
#[derive(Clone, Debug)]
pub struct ThreadedResourceLoader {
    inner: Arc<LoaderInner>,
}

impl Default for ThreadedResourceLoader {
    fn default() -> Self {
        Self::new()
    }
}

impl ThreadedResourceLoader {
    /// Creates a new `ThreadedResourceLoader` with an empty cache and UID registry.
    pub fn new() -> Self {
        Self::with_uid_registry(UidRegistry::new())
    }

    /// Creates a loader with an initialized `UidRegistry` and a bounded worker pool (`<= 8`).
    pub fn with_uid_registry(registry: UidRegistry) -> Self {
        let max_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, MAX_LOADER_WORKERS);
        let core = Arc::new(LoaderCore {
            uid_registry: Mutex::new(registry),
            virtual_files: Mutex::new(BTreeMap::new()),
            project_root: Mutex::new(None),
            state: Mutex::new(LoaderState::default()),
            state_cvar: Condvar::new(),
            queue: Mutex::new(WorkQueue::default()),
            queue_cvar: Condvar::new(),
            dispatched_jobs: AtomicUsize::new(0),
        });
        let pool = WorkerPool::new(core.clone(), max_workers);
        Self {
            inner: Arc::new(LoaderInner { core, pool }),
        }
    }

    /// Creates a loader confined to a canonicalized on-disk project root directory.
    pub fn with_project_root(root: impl Into<PathBuf>) -> Result<Self, ResourceLoaderError> {
        let loader = Self::new();
        loader.set_project_root(root)?;
        Ok(loader)
    }

    /// Configures a canonicalized on-disk project root directory for filesystem fallback reads.
    ///
    /// Without a project root, the loader serves only registered virtual files and refuses
    /// arbitrary host filesystem reads.
    pub fn set_project_root(&self, root: impl Into<PathBuf>) -> Result<(), ResourceLoaderError> {
        let root_path = root.into();
        let canonical = std::fs::canonicalize(&root_path).map_err(|e| {
            ResourceLoaderError::NotFound(format!(
                "invalid project root '{}': {e}",
                root_path.display()
            ))
        })?;
        *lock_unpoisoned(&self.inner.core.project_root) = Some(canonical);
        Ok(())
    }

    /// Registers an in-memory virtual file (e.g. for testing, embedded templates, or `port://` ROM streams).
    pub fn register_virtual(&self, path: impl Into<String>, bytes: Vec<u8>) {
        let p = path.into();
        lock_unpoisoned(&self.inner.core.virtual_files).insert(p, bytes);
    }

    /// Registers a UID mapping in the loader's registry.
    pub fn register_uid(&self, uid: impl Into<String>, res_path: impl Into<String>) {
        lock_unpoisoned(&self.inner.core.uid_registry).register(uid, res_path);
    }

    /// Number of currently spawned pool worker threads (always `<= MAX_LOADER_WORKERS`).
    #[must_use]
    pub fn active_worker_count(&self) -> usize {
        self.inner.pool.active_worker_count()
    }

    /// Total number of unique background load jobs dispatched by this loader.
    #[must_use]
    pub fn dispatched_job_count(&self) -> usize {
        self.inner.core.dispatched_jobs.load(Ordering::Relaxed)
    }

    /// Resolves a path, translating `uid://...` to `res://...` if necessary.
    pub fn resolve_path(&self, path: &str) -> Result<String, ResourceLoaderError> {
        if path.starts_with("uid://") {
            let reg = lock_unpoisoned(&self.inner.core.uid_registry);
            let target = reg
                .get_path(path)
                .ok_or_else(|| ResourceLoaderError::UnresolvedUid(path.to_string()))?;
            Ok(target.to_string())
        } else {
            Ok(path.to_string())
        }
    }

    /// Starts asynchronous background loading of the resource at `path` (deduplicated by `resolved_path`).
    ///
    /// Mirrors Godot 4's `ResourceLoader::load_threaded_request`.
    pub fn load_threaded_request(&self, path: &str) -> Result<(), ResourceLoaderError> {
        let resolved_path = self.resolve_path(path)?;

        let should_dispatch = {
            let mut state = lock_unpoisoned(&self.inner.core.state);

            // Fast path: already cached under either alias or resolved_path
            if let Some(loaded) = state
                .cache
                .get(path)
                .or_else(|| state.cache.get(&resolved_path))
                .cloned()
            {
                state
                    .status
                    .insert(path.to_string(), ThreadLoadStatus::ThreadLoadLoaded);
                state
                    .status
                    .insert(resolved_path.clone(), ThreadLoadStatus::ThreadLoadLoaded);
                state.errors.remove(path);
                state.errors.remove(&resolved_path);
                if path != resolved_path {
                    state.cache.insert(path.to_string(), loaded);
                }
                return Ok(());
            }

            // Deduplicate in-flight loads by canonical `resolved_path`!
            if state.status.get(&resolved_path) == Some(&ThreadLoadStatus::ThreadLoadInProgress)
                || state.status.get(path) == Some(&ThreadLoadStatus::ThreadLoadInProgress)
            {
                if path != resolved_path {
                    state
                        .status
                        .insert(path.to_string(), ThreadLoadStatus::ThreadLoadInProgress);
                    state.errors.remove(path);
                    let aliases = state
                        .in_flight_aliases
                        .entry(resolved_path.clone())
                        .or_default();
                    if !aliases.iter().any(|existing| existing == path) {
                        aliases.push(path.to_string());
                    }
                }
                false
            } else {
                state
                    .status
                    .insert(path.to_string(), ThreadLoadStatus::ThreadLoadInProgress);
                state.status.insert(
                    resolved_path.clone(),
                    ThreadLoadStatus::ThreadLoadInProgress,
                );
                state.errors.remove(path);
                state.errors.remove(&resolved_path);
                let aliases = state
                    .in_flight_aliases
                    .entry(resolved_path.clone())
                    .or_default();
                if path != resolved_path && !aliases.iter().any(|existing| existing == path) {
                    aliases.push(path.to_string());
                }
                true
            }
        };

        if should_dispatch {
            self.inner
                .core
                .dispatched_jobs
                .fetch_add(1, Ordering::Relaxed);
            self.inner.pool.enqueue(resolved_path);
        }

        Ok(())
    }

    /// Queries the status of an asynchronous load request.
    ///
    /// Mirrors Godot 4's `ResourceLoader::load_threaded_get_status`.
    pub fn load_threaded_get_status(
        &self,
        path: &str,
        progress: Option<&mut f32>,
    ) -> ThreadLoadStatus {
        let state = lock_unpoisoned(&self.inner.core.state);
        let s = state
            .status
            .get(path)
            .copied()
            .unwrap_or(ThreadLoadStatus::InvalidResource);

        if let Some(p) = progress {
            *p = match s {
                ThreadLoadStatus::ThreadLoadLoaded => 1.0,
                ThreadLoadStatus::ThreadLoadInProgress => 0.5,
                ThreadLoadStatus::ThreadLoadFailed => 0.0,
                ThreadLoadStatus::InvalidResource => 0.0,
            };
        }

        s
    }

    /// Retrieves the loaded resource from cache once loading completes.
    ///
    /// Mirrors Godot 4's `ResourceLoader::load_threaded_get`.
    pub fn load_threaded_get(
        &self,
        path: &str,
    ) -> Result<Arc<LoadedResource>, ResourceLoaderError> {
        let resolved = if path.starts_with("uid://") {
            self.resolve_path(path).ok()
        } else {
            None
        };

        let state = lock_unpoisoned(&self.inner.core.state);
        let status = state
            .status
            .get(path)
            .copied()
            .unwrap_or(ThreadLoadStatus::InvalidResource);

        match status {
            ThreadLoadStatus::ThreadLoadLoaded => state
                .cache
                .get(path)
                .or_else(|| resolved.as_deref().and_then(|r| state.cache.get(r)))
                .cloned()
                .ok_or_else(|| ResourceLoaderError::NotFound(path.to_string())),
            ThreadLoadStatus::ThreadLoadInProgress => {
                Err(ResourceLoaderError::StillInProgress(path.to_string()))
            }
            ThreadLoadStatus::ThreadLoadFailed => {
                let msg = state
                    .errors
                    .get(path)
                    .cloned()
                    .unwrap_or_else(|| "unknown load error".to_string());
                Err(ResourceLoaderError::LoadFailed {
                    path: path.to_string(),
                    error: msg,
                })
            }
            ThreadLoadStatus::InvalidResource => {
                Err(ResourceLoaderError::NotRequested(path.to_string()))
            }
        }
    }

    /// Synchronously waits until asynchronous loading finishes or times out using `Condvar` signaling.
    pub fn load_threaded_wait(
        &self,
        path: &str,
        timeout: Option<Duration>,
    ) -> Result<Arc<LoadedResource>, ResourceLoaderError> {
        let resolved_path = self.resolve_path(path)?;
        let current_status = self.load_threaded_get_status(path, None);
        if current_status == ThreadLoadStatus::InvalidResource {
            self.load_threaded_request(path)?;
        }

        let max_duration = timeout.unwrap_or(Duration::from_secs(5));
        let deadline = Instant::now() + max_duration;

        let mut state = lock_unpoisoned(&self.inner.core.state);
        loop {
            let status = state
                .status
                .get(path)
                .or_else(|| state.status.get(&resolved_path))
                .copied()
                .unwrap_or(ThreadLoadStatus::InvalidResource);
            match status {
                ThreadLoadStatus::ThreadLoadLoaded => {
                    return state
                        .cache
                        .get(path)
                        .or_else(|| state.cache.get(&resolved_path))
                        .cloned()
                        .ok_or_else(|| ResourceLoaderError::NotFound(path.to_string()));
                }
                ThreadLoadStatus::ThreadLoadFailed => {
                    let msg = state
                        .errors
                        .get(path)
                        .or_else(|| state.errors.get(&resolved_path))
                        .cloned()
                        .unwrap_or_else(|| "unknown load error".to_string());
                    return Err(ResourceLoaderError::LoadFailed {
                        path: path.to_string(),
                        error: msg,
                    });
                }
                ThreadLoadStatus::ThreadLoadInProgress => {
                    let now = Instant::now();
                    if now >= deadline {
                        return Err(ResourceLoaderError::Timeout(path.to_string()));
                    }
                    let remaining = deadline - now;
                    let (guard, wait_res) = self
                        .inner
                        .core
                        .state_cvar
                        .wait_timeout(state, remaining)
                        .unwrap_or_else(PoisonError::into_inner);
                    state = guard;
                    if wait_res.timed_out() {
                        let post_status = state
                            .status
                            .get(path)
                            .or_else(|| state.status.get(&resolved_path))
                            .copied()
                            .unwrap_or(ThreadLoadStatus::InvalidResource);
                        if post_status == ThreadLoadStatus::ThreadLoadInProgress {
                            return Err(ResourceLoaderError::Timeout(path.to_string()));
                        }
                    }
                }
                ThreadLoadStatus::InvalidResource => {
                    return Err(ResourceLoaderError::NotRequested(path.to_string()));
                }
            }
        }
    }

    /// Checks if a resource is already loaded in the cache.
    pub fn has_cached(&self, path: &str) -> bool {
        let resolved = if path.starts_with("uid://") {
            self.resolve_path(path).ok()
        } else {
            None
        };
        let state = lock_unpoisoned(&self.inner.core.state);
        state.cache.contains_key(path)
            || resolved
                .as_deref()
                .is_some_and(|r| state.cache.contains_key(r))
    }

    /// Clears the in-memory cache and status table.
    pub fn clear_cache(&self) {
        let mut state = lock_unpoisoned(&self.inner.core.state);
        state.cache.clear();
        state.status.clear();
        state.errors.clear();
        state.in_flight_aliases.clear();
        self.inner.core.state_cvar.notify_all();
    }
}

fn read_confined_project_file(
    canonical_root: &Path,
    resolved_path: &str,
) -> Result<Vec<u8>, ResourceLoaderError> {
    let stripped = resolved_path
        .trim()
        .strip_prefix("res://")
        .or_else(|| resolved_path.trim().strip_prefix("port://"))
        .unwrap_or_else(|| resolved_path.trim());

    let rel_path = Path::new(stripped);
    if stripped.is_empty() || rel_path.is_absolute() {
        return Err(ResourceLoaderError::NotFound(format!(
            "root confinement rejected path '{resolved_path}'"
        )));
    }
    for comp in rel_path.components() {
        match comp {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(ResourceLoaderError::NotFound(format!(
                    "path traversal rejected for '{resolved_path}'"
                )));
            }
        }
    }

    let candidate = canonical_root.join(rel_path);
    let canonical_target = std::fs::canonicalize(&candidate)
        .map_err(|e| ResourceLoaderError::NotFound(format!("{resolved_path}: {e}")))?;
    if !canonical_target.starts_with(canonical_root) {
        return Err(ResourceLoaderError::NotFound(format!(
            "symlink escape rejected for '{resolved_path}'"
        )));
    }

    std::fs::read(&canonical_target)
        .map_err(|e| ResourceLoaderError::NotFound(format!("{resolved_path}: {e}")))
}

fn load_resource_bytes(
    core: &LoaderCore,
    resolved_path: &str,
) -> Result<LoadedResource, ResourceLoaderError> {
    // 1. Fetch raw bytes from virtual memory store or root-confined project directory
    let bytes = {
        let virt = lock_unpoisoned(&core.virtual_files);
        virt.get(resolved_path).cloned()
    };

    let raw_bytes = match bytes {
        Some(b) => b,
        None => {
            let root = lock_unpoisoned(&core.project_root).clone();
            match root {
                Some(canonical_root) => read_confined_project_file(&canonical_root, resolved_path)?,
                None => {
                    return Err(ResourceLoaderError::NotFound(format!(
                        "resource '{resolved_path}' not registered in virtual store (no project root configured)"
                    )));
                }
            }
        }
    };

    // 2. Determine decoder based on file extension or magic bytes
    if resolved_path.ends_with(".tscn") {
        let text = std::str::from_utf8(&raw_bytes)
            .map_err(|e| ResourceLoaderError::ParseError(e.to_string()))?;
        let ir =
            parse_tscn_to_ir(text).map_err(|e| ResourceLoaderError::ParseError(e.to_string()))?;
        Ok(LoadedResource::Scene(ir))
    } else if resolved_path.ends_with(".fscn") {
        let text = std::str::from_utf8(&raw_bytes)
            .map_err(|e| ResourceLoaderError::ParseError(e.to_string()))?;
        let ir = IrScene::from_fscn_str(text)
            .map_err(|e| ResourceLoaderError::ParseError(e.to_string()))?;
        Ok(LoadedResource::Scene(ir))
    } else if resolved_path.ends_with(".tres") {
        let text = std::str::from_utf8(&raw_bytes)
            .map_err(|e| ResourceLoaderError::ParseError(e.to_string()))?;
        let tres = parse_tres(text).map_err(|e| ResourceLoaderError::ParseError(e.to_string()))?;
        Ok(LoadedResource::Tres(tres))
    } else if resolved_path.ends_with(".glb")
        || resolved_path.ends_with(".gltf")
        || raw_bytes.starts_with(b"glTF")
    {
        let bundle = import_glb_bytes_to_ir(&raw_bytes, None)
            .map_err(|e| ResourceLoaderError::ParseError(e.to_string()))?;
        Ok(LoadedResource::Glb(bundle))
    } else {
        Ok(LoadedResource::Raw(raw_bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gltf_import::build_sample_rigged_character_glb;

    #[test]
    fn uid_registry_bidirectional_and_cache_serialization() {
        let mut reg = UidRegistry::new();
        let path1 = "res://levels/level_01.tscn";
        let uid1 = reg.ensure_uid(path1);
        assert!(uid1.starts_with("uid://"));

        assert_eq!(reg.get_path(&uid1), Some(path1));
        assert_eq!(reg.get_uid(path1), Some(uid1.as_str()));

        // Ensure idempotence
        let uid1_re = reg.ensure_uid(path1);
        assert_eq!(uid1, uid1_re);

        // Save cache
        let cache_text = reg.save_cache_text();
        assert!(cache_text.contains("res://levels/level_01.tscn:::uid://"));

        // Load into fresh registry
        let mut reg2 = UidRegistry::new();
        reg2.load_cache_text(&cache_text);
        assert_eq!(reg2.get_path(&uid1), Some(path1));
        assert_eq!(reg2.get_uid(path1), Some(uid1.as_str()));
    }

    #[test]
    fn threaded_loader_loads_tscn_tres_fscn_glb() {
        let loader = ThreadedResourceLoader::new();

        // 1. Register virtual .tscn
        let tscn =
            "[gd_scene format=3 uid=\"uid://test_scene\"]\n[node name=\"Root\" type=\"Node3D\"]\n";
        loader.register_virtual("res://scenes/test.tscn", tscn.as_bytes().to_vec());

        // 2. Register virtual .fscn
        let fscn = "[foreplay_scene name=\"FscnTest\" format=1]\n[node id=\"1:1\" name=\"Root\" type=\"Node3D\"]\n";
        loader.register_virtual("res://scenes/test.fscn", fscn.as_bytes().to_vec());

        // 3. Register virtual .tres
        let tres = "[gd_resource type=\"BoxShape3D\" format=3 uid=\"uid://box_shape\"]\n[resource]\nsize = Vector3(1, 2, 3)\n";
        loader.register_virtual("res://shapes/box.tres", tres.as_bytes().to_vec());

        // 4. Register virtual .glb
        let glb_bytes = build_sample_rigged_character_glb();
        loader.register_virtual("res://models/character.glb", glb_bytes);

        // Request loads
        loader
            .load_threaded_request("res://scenes/test.tscn")
            .unwrap();
        loader
            .load_threaded_request("res://scenes/test.fscn")
            .unwrap();
        loader
            .load_threaded_request("res://shapes/box.tres")
            .unwrap();
        loader
            .load_threaded_request("res://models/character.glb")
            .unwrap();

        // Wait and verify .tscn
        let res_tscn = loader
            .load_threaded_wait("res://scenes/test.tscn", None)
            .unwrap();
        assert!(res_tscn.as_scene().is_some());

        // Wait and verify .fscn
        let res_fscn = loader
            .load_threaded_wait("res://scenes/test.fscn", None)
            .unwrap();
        assert_eq!(res_fscn.as_scene().unwrap().name, "FscnTest");

        // Wait and verify .tres
        let res_tres = loader
            .load_threaded_wait("res://shapes/box.tres", None)
            .unwrap();
        assert_eq!(res_tres.as_tres().unwrap().header.res_type, "BoxShape3D");

        // Wait and verify .glb
        let res_glb = loader
            .load_threaded_wait("res://models/character.glb", None)
            .unwrap();
        let bundle = res_glb.as_glb().unwrap();
        assert_eq!(bundle.scene.name, "RiggedCharacterScene");
        assert_eq!(bundle.skins.len(), 1);
    }

    #[test]
    fn threaded_loader_uid_resolution_and_deduplication() {
        let loader = ThreadedResourceLoader::new();
        let tscn =
            "[gd_scene format=3 uid=\"uid://portal\"]\n[node name=\"Portal\" type=\"Node3D\"]\n";
        loader.register_virtual("res://portal.tscn", tscn.as_bytes().to_vec());

        let uid = "uid://portal_12345";
        loader.register_uid(uid, "res://portal.tscn");

        // Request via UID
        loader.load_threaded_request(uid).expect("request via UID");

        // Query status with progress
        let mut progress = 0.0f32;
        let _ = loader.load_threaded_get_status(uid, Some(&mut progress));

        let res = loader.load_threaded_wait(uid, None).expect("load via UID");
        assert!(res.as_scene().is_some());

        // Verify cached under both UID and res:// path
        assert!(loader.has_cached(uid));
        assert!(loader.has_cached("res://portal.tscn"));
    }

    #[test]
    fn threaded_loader_reports_failure_for_missing_resource() {
        let loader = ThreadedResourceLoader::new();
        let missing = "res://does_not_exist.tscn";

        let _ = loader.load_threaded_request(missing);
        let res = loader.load_threaded_wait(missing, Some(Duration::from_millis(500)));
        assert!(res.is_err());

        let status = loader.load_threaded_get_status(missing, None);
        assert_eq!(status, ThreadLoadStatus::ThreadLoadFailed);
    }

    #[test]
    fn threaded_loader_request_uid_alias_for_cached_res_does_not_deadlock() {
        let loader = ThreadedResourceLoader::new();
        let res_path = "res://scenes/cached_first.tscn";
        let uid = "uid://cached_first_alias";
        let tscn =
            "[gd_scene format=3 uid=\"uid://cached_first_alias\"]\n[node name=\"Root\" type=\"Node3D\"]\n";
        loader.register_virtual(res_path, tscn.as_bytes().to_vec());
        loader.register_uid(uid, res_path);

        // 1. Load via res:// first so the cache holds `res_path` but not `uid`.
        let loaded_by_path = loader
            .load_threaded_wait(res_path, Some(Duration::from_secs(2)))
            .expect("load via res:// path");
        assert!(loader.has_cached(res_path));

        // 2. Request via uid:// alias with a hard 2s timeout guard so a re-entrant
        //    cache lock self-deadlock fails fast instead of hanging CI.
        let loader_clone = loader.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        let handle = std::thread::spawn(move || {
            let res = loader_clone.load_threaded_request(uid);
            let _ = tx.send(res);
        });

        let req_result = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("load_threaded_request deadlocked when requesting uid:// alias of cached res:// resource");
        req_result.expect("uid:// alias request should succeed");
        handle.join().expect("worker thread should exit cleanly");

        assert_eq!(
            loader.load_threaded_get_status(uid, None),
            ThreadLoadStatus::ThreadLoadLoaded
        );
        let loaded_by_uid = loader
            .load_threaded_get(uid)
            .expect("uid:// alias should resolve from cache");
        assert!(Arc::ptr_eq(&loaded_by_path, &loaded_by_uid));
        assert!(loader.has_cached(uid));
    }

    #[test]
    fn threaded_loader_wait_uid_alias_for_cached_res_does_not_deadlock() {
        let loader = ThreadedResourceLoader::new();
        let res_path = "res://scenes/wait_alias.tscn";
        let uid = "uid://wait_alias_01";
        let tscn =
            "[gd_scene format=3 uid=\"uid://wait_alias_01\"]\n[node name=\"Root\" type=\"Node3D\"]\n";
        loader.register_virtual(res_path, tscn.as_bytes().to_vec());
        loader.register_uid(uid, res_path);

        let loaded_by_path = loader
            .load_threaded_wait(res_path, Some(Duration::from_secs(2)))
            .expect("load via res:// path");

        let loader_clone = loader.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        let handle = std::thread::spawn(move || {
            let res = loader_clone.load_threaded_wait(uid, Some(Duration::from_secs(2)));
            let _ = tx.send(res);
        });

        let loaded_by_uid = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("load_threaded_wait deadlocked on uid:// alias of cached res:// resource")
            .expect("load_threaded_wait should return cached resource");
        handle.join().expect("worker thread should exit cleanly");

        assert!(Arc::ptr_eq(&loaded_by_path, &loaded_by_uid));
    }

    #[test]
    fn threaded_loader_concurrent_alias_queries_and_clear_cache_never_deadlock_or_tear() {
        let loader = ThreadedResourceLoader::new();
        let res_path = "res://scenes/concurrent.tscn";
        let uid = "uid://concurrent_01";
        let tscn =
            "[gd_scene format=3 uid=\"uid://concurrent_01\"]\n[node name=\"Root\" type=\"Node3D\"]\n";
        loader.register_virtual(res_path, tscn.as_bytes().to_vec());
        loader.register_uid(uid, res_path);

        let (tx, rx) = std::sync::mpsc::channel();
        let loader_bg = loader.clone();
        let handle = std::thread::spawn(move || {
            for i in 0..32 {
                let alias = format!("uid://concurrent_dyn_{i}");
                loader_bg.register_uid(alias.clone(), res_path);
                let _ = loader_bg.load_threaded_wait(res_path, Some(Duration::from_secs(2)));
                loader_bg
                    .load_threaded_request(&alias)
                    .expect("dynamic alias request must not deadlock");
                assert!(loader_bg.has_cached(&alias));
                let _ = loader_bg.load_threaded_get(&alias);
                if i % 4 == 0 {
                    loader_bg.clear_cache();
                }
            }
            let _ = tx.send(());
        });

        rx.recv_timeout(Duration::from_secs(5))
            .expect("concurrent UID registration, lookup, and cache clear deadlocked");
        handle.join().expect("worker thread should exit cleanly");
    }

    #[test]
    fn threaded_loader_enforces_root_confinement_and_blocks_host_reads() {
        use std::time::{SystemTime, UNIX_EPOCH};

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("time")
            .as_nanos();
        let base = std::env::temp_dir().join(format!(
            "foreplay_loader_confine_{}_{}",
            std::process::id(),
            nanos
        ));
        let project_root = base.join("project");
        let outside_file = base.join("secret.txt");
        std::fs::create_dir_all(&project_root).expect("mkdir");
        std::fs::write(&outside_file, b"HOST_SECRET").expect("write outside");
        std::fs::write(
            project_root.join("level.tscn"),
            "[gd_scene format=3]\n[node name=\"Confined\" type=\"Node3D\"]\n",
        )
        .expect("write inside");

        // 1. Virtual-only loader refuses arbitrary host absolute path reads
        let virtual_loader = ThreadedResourceLoader::new();
        let abs_str = outside_file.to_string_lossy().to_string();
        let res = virtual_loader.load_threaded_wait(&abs_str, Some(Duration::from_secs(2)));
        assert!(
            res.is_err(),
            "virtual-only loader must block host file reads"
        );

        // 2. Root-confined loader allows inside files, blocks traversal and absolute paths
        let confined = ThreadedResourceLoader::with_project_root(&project_root).expect("root");
        let ok = confined
            .load_threaded_wait("res://level.tscn", Some(Duration::from_secs(2)))
            .expect("inside project root should load");
        assert_eq!(ok.as_scene().unwrap().name, "Confined");

        assert!(
            confined
                .load_threaded_wait("res://../secret.txt", Some(Duration::from_secs(2)))
                .is_err(),
            "parent traversal must fail"
        );
        assert!(
            confined
                .load_threaded_wait(&abs_str, Some(Duration::from_secs(2)))
                .is_err(),
            "absolute host path outside project root must fail"
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            symlink(&outside_file, project_root.join("escape_link.txt")).expect("symlink");
            assert!(
                confined
                    .load_threaded_wait("res://escape_link.txt", Some(Duration::from_secs(2)))
                    .is_err(),
                "symlink escaping project root must fail"
            );
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn threaded_loader_bounds_worker_pool_and_deduplicates_in_flight_aliases() {
        let loader = ThreadedResourceLoader::new();
        let tscn = "[gd_scene format=3]\n[node name=\"Burst\" type=\"Node3D\"]\n";

        // Burst 64 unique resources and verify pool never exceeds MAX_LOADER_WORKERS (<= 8)
        for i in 0..64 {
            let p = format!("res://burst/scene_{i}.tscn");
            loader.register_virtual(&p, tscn.as_bytes().to_vec());
            loader.load_threaded_request(&p).expect("request burst");
        }
        assert!(
            loader.active_worker_count() <= MAX_LOADER_WORKERS,
            "worker count {} exceeded MAX_LOADER_WORKERS ({MAX_LOADER_WORKERS})",
            loader.active_worker_count()
        );
        for i in 0..64 {
            let p = format!("res://burst/scene_{i}.tscn");
            let loaded = loader
                .load_threaded_wait(&p, Some(Duration::from_secs(5)))
                .expect("burst wait");
            assert_eq!(loaded.as_scene().unwrap().name, "Burst");
        }
        assert_eq!(loader.dispatched_job_count(), 64);

        // Request via res:// and uid:// aliases -> deduplicated to 1 single dispatch
        let res_path = "res://dedup/hero.tscn";
        let uid = "uid://dedup_hero_01";
        loader.register_virtual(res_path, tscn.as_bytes().to_vec());
        loader.register_uid(uid, res_path);

        let before = loader.dispatched_job_count();
        loader.load_threaded_request(res_path).expect("req res");
        loader.load_threaded_request(uid).expect("req uid alias");
        let a = loader
            .load_threaded_wait(res_path, Some(Duration::from_secs(2)))
            .expect("wait res");
        let b = loader
            .load_threaded_wait(uid, Some(Duration::from_secs(2)))
            .expect("wait uid");
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(
            loader.dispatched_job_count(),
            before + 1,
            "alias requests for same resolved_path must dispatch only 1 job"
        );
    }
}
