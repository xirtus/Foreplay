// SPDX-License-Identifier: MPL-2.0
//! Compare-and-publish journal for opaque desktop saves. Behavioral references:
//! HyperSaveStoreTests.cpp (recovery) and HyperSavePublisherTests.cpp (stale
//! publications). This is an independent file format and implementation.
//!
//! A stable lock file coordinates cooperating readers and writers on a local
//! filesystem. Never replace that lock or change the directory while in use.
//! Each commit replaces only the older generation, after syncing a staging
//! file. CRC-32 detects accidental corruption, not malicious modifications.
//! Use a user-owned directory. Symlinked journal files are rejected, but this
//! is not a sandbox against an attacker controlling the parent directory.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub const MAX_PAYLOAD: usize = 8 * 1024 * 1024;
const MAGIC: &[u8; 8] = b"FPSLOT\0\0";
const VERSION: u32 = 1;
// Eight-byte magic, version u32, revision u64, payload length u32, CRC u32.
// All integers little endian. CRC covers the first 24 bytes and the payload.
const HEADER: usize = 28;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Generation {
    pub revision: u64,
    pub payload: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct SaveSlot {
    directory: PathBuf,
    slot: String,
}

fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(ErrorKind::InvalidInput, reason)
}

fn desktop() -> io::Result<()> {
    if cfg!(all(
        any(
            target_os = "linux",
            target_os = "windows",
            target_os = "macos"
        ),
        not(any(feature = "sexos-userspace", feature = "webgpu-browser"))
    )) {
        Ok(())
    } else {
        Err(io::Error::new(
            ErrorKind::Unsupported,
            "save journal requires a desktop filesystem",
        ))
    }
}

fn name(value: &str) -> io::Result<()> {
    let mut bytes = value.bytes();
    if value.len() > 64
        || !bytes.next().is_some_and(|c| c.is_ascii_alphanumeric())
        || !bytes.all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-' | b'.'))
        || value.ends_with('.')
        || value.contains("..")
    {
        return Err(invalid("invalid save name"));
    }
    let base = value.split('.').next().unwrap().to_ascii_uppercase();
    if matches!(base.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || (base.len() == 4
            && matches!(&base[..3], "COM" | "LPT")
            && base.as_bytes()[3].is_ascii_digit())
    {
        return Err(invalid("reserved device name"));
    }
    Ok(())
}

fn user_root() -> io::Result<PathBuf> {
    let absolute = |key| {
        std::env::var_os(key)
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
    };
    let root = if cfg!(target_os = "macos") {
        absolute("HOME").map(|p| p.join("Library/Application Support"))
    } else if cfg!(target_os = "windows") {
        absolute("LOCALAPPDATA")
            .or_else(|| absolute("USERPROFILE").map(|p| p.join("AppData/Local")))
    } else {
        absolute("XDG_DATA_HOME").or_else(|| absolute("HOME").map(|p| p.join(".local/share")))
    };
    root.ok_or_else(|| io::Error::new(ErrorKind::NotFound, "no absolute user data directory"))
}

const CRC_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut bit = 0;
        while bit < 8 {
            c = if c & 1 == 0 {
                c >> 1
            } else {
                (c >> 1) ^ 0xedb88320
            };
            bit += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

fn checksum(prefix: &[u8], payload: &[u8]) -> u32 {
    let mut state = !0u32;
    for &b in prefix.iter().chain(payload) {
        state = CRC_TABLE[((state as u8) ^ b) as usize] ^ (state >> 8);
    }
    !state
}

fn header(revision: u64, payload: &[u8]) -> [u8; HEADER] {
    let mut bytes = [0; HEADER];
    bytes[..8].copy_from_slice(MAGIC);
    bytes[8..12].copy_from_slice(&VERSION.to_le_bytes());
    bytes[12..20].copy_from_slice(&revision.to_le_bytes());
    bytes[20..24].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    let crc = checksum(&bytes[..24], payload);
    bytes[24..].copy_from_slice(&crc.to_le_bytes());
    bytes
}

// Absence and format damage permit fallback. A filesystem error such as an
// unreadable newer generation must stop publication, even if the older reads.
fn regular(path: &Path) -> io::Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(m) if m.is_file() => Ok(true),
        Ok(_) => Err(invalid("journal entry is not a regular file")),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

fn decode_bytes(bytes: &[u8], side: u64) -> Option<Generation> {
    if !(HEADER..=(HEADER + MAX_PAYLOAD)).contains(&bytes.len()) {
        return None;
    }
    let h = &bytes[..HEADER];
    let revision = u64::from_le_bytes(h[12..20].try_into().ok()?);
    let declared = u32::from_le_bytes(h[20..24].try_into().ok()?) as usize;
    if &h[..8] != MAGIC
        || h[8..12] != VERSION.to_le_bytes()
        || revision == 0
        || revision % 2 != side
        || declared != bytes.len() - HEADER
    {
        return None;
    }
    let payload = &bytes[HEADER..];
    if checksum(&h[..24], payload).to_le_bytes() != h[24..] {
        return None;
    }
    Some(Generation {
        revision,
        payload: payload.to_vec(),
    })
}

fn decode(path: &Path, side: u64) -> io::Result<Option<Generation>> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    if !(HEADER as u64..=(HEADER + MAX_PAYLOAD) as u64).contains(&len) {
        return Ok(None);
    }
    let mut bytes = vec![0; len as usize];
    file.read_exact(&mut bytes)?;
    Ok(decode_bytes(&bytes, side))
}

fn scan_storage_generations<S: SaveSlotStorage + ?Sized>(
    storage: &S,
    key_a: &str,
    key_b: &str,
) -> io::Result<Vec<Generation>> {
    let mut any = false;
    let mut valid = Vec::with_capacity(2);
    for (side, key) in [(0u64, key_b), (1u64, key_a)] {
        if let Some(bytes) = storage.read_entry(key)? {
            any = true;
            if let Some(g) = decode_bytes(&bytes, side) {
                valid.push(g);
            }
        }
    }
    if any && valid.is_empty() {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            "no intact save generation",
        ));
    }
    valid.sort_unstable_by_key(|g| std::cmp::Reverse(g.revision));
    Ok(valid)
}

/// Execute an atomic compare-and-publish across `key_a` (odd revisions) and `key_b` (even
/// revisions) on a single-owner or already-locked [`SaveSlotStorage`].
pub fn compare_and_publish_in_storage<S: SaveSlotStorage + ?Sized>(
    storage: &mut S,
    key_a: &str,
    key_b: &str,
    expected_revision: u64,
    payload: &[u8],
) -> io::Result<u64> {
    if payload.len() > MAX_PAYLOAD {
        return Err(invalid("save exceeds 8 MiB"));
    }
    let head = scan_storage_generations(storage, key_a, key_b)?
        .first()
        .map_or(0, |g| g.revision);
    if head != expected_revision {
        return Err(io::Error::new(
            ErrorKind::AlreadyExists,
            "stale save revision",
        ));
    }
    let next = head
        .checked_add(1)
        .ok_or_else(|| invalid("save revision exhausted"))?;
    let mut envelope = Vec::with_capacity(HEADER + payload.len());
    envelope.extend_from_slice(&header(next, payload));
    envelope.extend_from_slice(payload);
    let key = if next.is_multiple_of(2) { key_b } else { key_a };
    storage.write_entry(key, &envelope)?;
    Ok(next)
}

/// Abstract storage backend for compare-and-publish save slots on non-desktop targets
/// (`wasm32` / browser VFS, `sexos-userspace` VFS, or deterministic in-memory stores).
pub trait SaveSlotStorage {
    /// Read raw envelope bytes for `key`, returning `Ok(None)` when absent.
    fn read_entry(&self, key: &str) -> io::Result<Option<Vec<u8>>>;
    /// Atomically store raw envelope bytes for `key`.
    fn write_entry(&mut self, key: &str, bytes: &[u8]) -> io::Result<()>;
    /// Remove `key` if present.
    fn remove_entry(&mut self, key: &str) -> io::Result<()>;

    /// Atomically scan `key_a` / `key_b`, verify the newest intact revision equals
    /// `expected_revision`, and publish `payload` into the older generation slot.
    ///
    /// Shared/concurrent backends (e.g. [`SharedInMemorySaveStorage`], `Arc<Mutex<S>>`,
    /// IndexedDB readwrite transactions, or SexOS VFS locks) MUST hold their transaction or lock
    /// across both scan and write so two concurrent writers never both succeed for the same
    /// `expected_revision`.
    fn compare_and_publish(
        &mut self,
        key_a: &str,
        key_b: &str,
        expected_revision: u64,
        payload: &[u8],
    ) -> io::Result<u64> {
        compare_and_publish_in_storage(self, key_a, key_b, expected_revision, payload)
    }

    /// Atomically read both generation slots under the backend's lock/transaction so concurrent
    /// writers cannot observe torn A/B snapshots.
    fn read_generations(&self, key_a: &str, key_b: &str) -> io::Result<Vec<Generation>> {
        scan_storage_generations(self, key_a, key_b)
    }
}

impl<S: SaveSlotStorage> SaveSlotStorage for Arc<Mutex<S>> {
    fn read_entry(&self, key: &str) -> io::Result<Option<Vec<u8>>> {
        let guard = self
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.read_entry(key)
    }

    fn write_entry(&mut self, key: &str, bytes: &[u8]) -> io::Result<()> {
        let mut guard = self
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.write_entry(key, bytes)
    }

    fn remove_entry(&mut self, key: &str) -> io::Result<()> {
        let mut guard = self
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.remove_entry(key)
    }

    fn compare_and_publish(
        &mut self,
        key_a: &str,
        key_b: &str,
        expected_revision: u64,
        payload: &[u8],
    ) -> io::Result<u64> {
        let mut guard = self
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.compare_and_publish(key_a, key_b, expected_revision, payload)
    }

    fn read_generations(&self, key_a: &str, key_b: &str) -> io::Result<Vec<Generation>> {
        let guard = self
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.read_generations(key_a, key_b)
    }
}

/// Thread-safe shared handle to an [`InMemorySaveStorage`] with atomic compare-and-publish across
/// multiple [`VfsSaveSlot`] instances.
pub type SharedInMemorySaveStorage = Arc<Mutex<InMemorySaveStorage>>;

/// Deterministic in-memory [`SaveSlotStorage`] with optional byte quota enforcement.
///
/// Suitable for `wasm32`, `sexos-userspace` VFS bridges, and headless tests without touching
/// host filesystems.
#[derive(Clone, Debug, Default)]
pub struct InMemorySaveStorage {
    entries: BTreeMap<String, Vec<u8>>,
    max_total_bytes: Option<usize>,
}

impl InMemorySaveStorage {
    /// Create an unbounded in-memory save storage.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create an in-memory save storage enforcing a strict total byte quota.
    #[must_use]
    pub fn with_quota_bytes(max_total_bytes: usize) -> Self {
        Self {
            entries: BTreeMap::new(),
            max_total_bytes: Some(max_total_bytes),
        }
    }

    /// Total payload + envelope bytes currently stored.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.entries.values().map(Vec::len).sum()
    }

    /// Number of stored keys.
    #[must_use]
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// Directly overwrite raw bytes for a key (for VFS hydration or corruption recovery tests).
    pub fn inject_raw_entry(&mut self, key: impl Into<String>, bytes: Vec<u8>) {
        self.entries.insert(key.into(), bytes);
    }
}

impl SaveSlotStorage for InMemorySaveStorage {
    fn read_entry(&self, key: &str) -> io::Result<Option<Vec<u8>>> {
        Ok(self.entries.get(key).cloned())
    }

    fn write_entry(&mut self, key: &str, bytes: &[u8]) -> io::Result<()> {
        if let Some(limit) = self.max_total_bytes {
            let existing = self.entries.get(key).map_or(0, Vec::len);
            let projected = self
                .total_bytes()
                .saturating_sub(existing)
                .saturating_add(bytes.len());
            if projected > limit {
                return Err(io::Error::new(
                    ErrorKind::WriteZero,
                    "in-memory save storage quota exceeded",
                ));
            }
        }
        self.entries.insert(key.to_owned(), bytes.to_vec());
        Ok(())
    }

    fn remove_entry(&mut self, key: &str) -> io::Result<()> {
        self.entries.remove(key);
        Ok(())
    }
}

/// Cross-platform compare-and-publish save slot backed by any [`SaveSlotStorage`]
/// (in-memory, `wasm32` browser VFS, or `sexos-userspace` VFS).
///
/// Enforces the exact same `FPSLOT\0\0` envelope, CRC-32 integrity check, name validation,
/// `MAX_PAYLOAD` cap, and A/B generation compare-and-publish rules as desktop [`SaveSlot`].
#[derive(Clone, Debug)]
pub struct VfsSaveSlot<S: SaveSlotStorage> {
    namespace: String,
    slot: String,
    storage: S,
}

impl<S: SaveSlotStorage> VfsSaveSlot<S> {
    /// Construct a VFS-backed save slot, validating both `namespace` and `slot` names.
    pub fn new(namespace: &str, slot: &str, storage: S) -> io::Result<Self> {
        name(namespace)?;
        name(slot)?;
        Ok(Self {
            namespace: namespace.to_owned(),
            slot: slot.to_owned(),
            storage,
        })
    }

    /// Logical storage key for a generation parity (`0` => `.b`, `1` => `.a`).
    #[must_use]
    pub fn generation_key(&self, revision: u64) -> String {
        let suffix = if revision.is_multiple_of(2) { "b" } else { "a" };
        format!("{}/{}.{}", self.namespace, self.slot, suffix)
    }

    /// Read-only access to the underlying storage backend.
    #[must_use]
    pub fn storage(&self) -> &S {
        &self.storage
    }

    /// Mutable access to the underlying storage backend.
    pub fn storage_mut(&mut self) -> &mut S {
        &mut self.storage
    }

    /// Consume this slot and return its storage backend.
    #[must_use]
    pub fn into_storage(self) -> S {
        self.storage
    }

    /// Return valid generations newest-first. Returns `Ok(vec![])` when empty, or
    /// `Err(ErrorKind::InvalidData)` when entries exist but none pass CRC-32 verification.
    pub fn candidates(&self) -> io::Result<Vec<Generation>> {
        let key_a = self.generation_key(1);
        let key_b = self.generation_key(0);
        self.storage.read_generations(&key_a, &key_b)
    }

    /// Compare against `expected_revision` (zero if empty) and atomically publish `payload` into
    /// the older A/B generation slot via [`SaveSlotStorage::compare_and_publish`]. Returns
    /// `Err(ErrorKind::AlreadyExists)` on stale revisions.
    pub fn publish(&mut self, expected_revision: u64, payload: &[u8]) -> io::Result<u64> {
        let key_a = self.generation_key(1);
        let key_b = self.generation_key(0);
        self.storage
            .compare_and_publish(&key_a, &key_b, expected_revision, payload)
    }
}

impl VfsSaveSlot<InMemorySaveStorage> {
    /// Convenience constructor for an in-memory save slot (for `wasm32` / `sexos-userspace` / tests).
    pub fn in_memory(namespace: &str, slot: &str) -> io::Result<Self> {
        Self::new(namespace, slot, InMemorySaveStorage::new())
    }
}

impl SaveSlot {
    /// Resolve a per-user application directory without creating files.
    pub fn user(app: &str, slot: &str) -> io::Result<Self> {
        desktop()?;
        name(app)?;
        Self::in_directory(user_root()?.join(app), slot)
    }

    /// The caller supplies the trusted parent. Relative paths are resolved
    /// once, so later changes in the working directory cannot redirect saves.
    pub fn in_directory(dir: impl AsRef<Path>, slot: &str) -> io::Result<Self> {
        desktop()?;
        name(slot)?;
        if dir.as_ref().as_os_str().is_empty() {
            return Err(invalid("empty save directory"));
        }
        Ok(Self {
            directory: std::path::absolute(dir)?,
            slot: slot.to_owned(),
        })
    }

    fn path(&self, suffix: &str) -> PathBuf {
        self.directory.join(format!("{}.{}", self.slot, suffix))
    }

    fn generation(&self, revision: u64) -> PathBuf {
        self.path(if revision.is_multiple_of(2) { "b" } else { "a" })
    }

    fn scan(&self) -> io::Result<Vec<Generation>> {
        let mut any = false;
        let mut valid = Vec::with_capacity(2);
        for side in 0..2 {
            let path = self.generation(side);
            if regular(&path)? {
                any = true;
                if let Some(g) = decode(&path, side)? {
                    valid.push(g);
                }
            }
        }
        if any && valid.is_empty() {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "no intact save generation",
            ));
        }
        valid.sort_unstable_by_key(|g| std::cmp::Reverse(g.revision));
        Ok(valid)
    }

    /// Newest valid envelope first. An empty vector means neither generation
    /// exists. InvalidData means files exist but none passed verification.
    /// Reading an empty slot has no filesystem effects.
    pub fn candidates(&self) -> io::Result<Vec<Generation>> {
        let path = self.path("lock");
        if !regular(&path)? {
            // Also support restored backups without their advisory lock. If
            // a first writer appeared during this scan, repeat under lock.
            let snapshot = self.scan();
            if !regular(&path)? {
                return snapshot;
            }
        }
        let lock = File::open(path)?;
        lock.lock_shared()?;
        self.scan()
    }

    /// Compare against the newest valid *envelope* revision (zero if empty).
    /// AlreadyExists signals a stale writer. On an I/O error re-read before
    /// retrying, since a directory sync can fail after the rename committed.
    pub fn publish(&self, expected_revision: u64, payload: &[u8]) -> io::Result<u64> {
        if payload.len() > MAX_PAYLOAD {
            return Err(invalid("save exceeds 8 MiB"));
        }
        fs::create_dir_all(&self.directory)?;
        let path = self.path("lock");
        regular(&path)?;
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;
        lock.lock()?;
        let head = self.scan()?.first().map_or(0, |g| g.revision);
        if head != expected_revision {
            return Err(io::Error::new(
                ErrorKind::AlreadyExists,
                "stale save revision",
            ));
        }
        let next = head
            .checked_add(1)
            .ok_or_else(|| invalid("save revision exhausted"))?;
        let pending = self.path("pending");
        // A prior process may have died before publication. Only the lock
        // holder can own this staging name and it is never a candidate.
        if regular(&pending)? {
            fs::remove_file(&pending)?;
        }
        let mut file = File::create_new(&pending)?;
        file.write_all(&header(next, payload))?;
        file.write_all(payload)?;
        file.sync_all()?;
        drop(file);
        fs::rename(pending, self.generation(next))?;
        #[cfg(unix)]
        File::open(&self.directory)?.sync_all()?;
        Ok(next)
    }
}

#[cfg(all(
    test,
    any(target_os = "macos", target_os = "linux", target_os = "windows"),
    not(any(feature = "sexos-userspace", feature = "webgpu-browser"))
))]
mod tests {
    use super::*;
    use std::process::{Command, Stdio};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Barrier};

    struct Scratch(PathBuf);
    impl Scratch {
        fn new() -> Self {
            static ID: AtomicU64 = AtomicU64::new(1);
            let root = std::env::temp_dir().join(format!(
                "foreplay-journal-{}-{}",
                std::process::id(),
                ID.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&root).unwrap();
            Self(root)
        }
        fn slot(&self) -> SaveSlot {
            SaveSlot::in_directory(self.0.join("saves"), "player-1").unwrap()
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn safe_names_and_no_files_before_publication() {
        let dir = Scratch::new();
        for n in [
            "",
            "..",
            ".hidden",
            "bad.",
            "a..b",
            "../escape",
            r"C:\temp",
            "a/b",
            r"a\b",
            "NUL",
            "com3",
            "con.bin",
            "LPT9.log",
            "out:stream",
            "oops\0",
            "foo ",
            "\u{1f30a}",
            &"x".repeat(65),
        ] {
            assert_eq!(
                SaveSlot::in_directory(&dir.0, n).unwrap_err().kind(),
                ErrorKind::InvalidInput
            );
            assert_eq!(
                SaveSlot::user(n, "save").unwrap_err().kind(),
                ErrorKind::InvalidInput
            );
        }
        let slot = dir.slot();
        assert!(slot.candidates().unwrap().is_empty());
        let too_big = vec![0; MAX_PAYLOAD + 1];
        assert_eq!(
            slot.publish(0, &too_big).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert!(!slot.directory.exists());
        assert_eq!(slot.publish(0, &too_big[..MAX_PAYLOAD]).unwrap(), 1);
        assert_eq!(slot.candidates().unwrap()[0].payload.len(), MAX_PAYLOAD);
    }

    #[test]
    fn crc_and_recovery_at_every_split_and_bit_flip() {
        assert_eq!(checksum(b"1234", b"56789"), 0xcbf43926);
        let dir = Scratch::new();
        let s = dir.slot();
        s.publish(0, b"first").unwrap();
        s.publish(1, b"second").unwrap();
        let path = s.generation(2);
        let good = fs::read(&path).unwrap();
        let older = Generation {
            revision: 1,
            payload: b"first".to_vec(),
        };
        let check = |bytes: &[u8]| {
            fs::write(&path, bytes).unwrap();
            assert_eq!(s.candidates().unwrap(), std::slice::from_ref(&older));
        };
        for i in 0..good.len() {
            check(&good[..i]);
        }
        for bit in 0..good.len() * 8 {
            let mut corrupt = good.clone();
            corrupt[bit / 8] ^= 1 << (bit % 8);
            check(&corrupt);
        }
        let mut wrong_version = good.clone();
        wrong_version[8] = 2;
        let crc = checksum(&wrong_version[..24], &wrong_version[HEADER..]);
        wrong_version[24..28].copy_from_slice(&crc.to_le_bytes());
        check(&wrong_version);
        let mut extra = good.clone();
        extra.push(0);
        check(&extra);
        fs::remove_file(&path).unwrap();
        assert_eq!(s.candidates().unwrap(), [older]);
        assert_eq!(
            s.publish(2, b"stale").unwrap_err().kind(),
            ErrorKind::AlreadyExists
        );
        assert_eq!(s.publish(1, b"recovered").unwrap(), 2);
        assert_eq!(s.publish(2, b"").unwrap(), 3);
        let heads = s.candidates().unwrap();
        assert_eq!((heads[0].revision, heads[1].revision), (3, 2));
        assert!(heads[0].payload.is_empty());
        assert_eq!(heads[1].payload, b"recovered");
    }

    #[test]
    fn both_damaged_or_single_invalid_never_reset() {
        let dir = Scratch::new();
        let s = dir.slot();
        s.publish(0, b"one").unwrap();
        s.publish(1, b"two").unwrap();
        fs::write(s.generation(1), b"x").unwrap();
        assert_eq!(s.candidates().unwrap()[0].revision, 2);
        fs::write(s.generation(2), b"y").unwrap();
        for i in 0..2 {
            assert_eq!(s.candidates().unwrap_err().kind(), ErrorKind::InvalidData);
            assert_eq!(
                s.publish(0, b"new").unwrap_err().kind(),
                ErrorKind::InvalidData
            );
            assert_eq!(fs::read(s.generation(2)).unwrap(), b"y");
            if i == 0 {
                assert_eq!(fs::read(s.generation(1)).unwrap(), b"x");
                fs::remove_file(s.generation(1)).unwrap();
            }
        }
    }

    #[test]
    fn staged_crash_never_publishes_or_displaces_the_head() {
        let dir = Scratch::new();
        let s = dir.slot();
        s.publish(0, b"one").unwrap();
        let mut prepared = header(2, b"abort").to_vec();
        prepared.extend_from_slice(b"abort");
        fs::write(s.path("pending"), &prepared).unwrap();
        assert_eq!(s.candidates().unwrap()[0].payload, b"one");
        assert_eq!(
            s.publish(0, b"stale").unwrap_err().kind(),
            ErrorKind::AlreadyExists
        );
        assert_eq!(fs::read(s.path("pending")).unwrap(), prepared);
        assert_eq!(s.publish(1, b"two").unwrap(), 2);
        assert_eq!(s.candidates().unwrap()[0].payload, b"two");
        assert!(!s.path("pending").exists());
        fs::remove_file(s.path("lock")).unwrap();
        assert_eq!(s.candidates().unwrap().len(), 2);
        assert!(!s.path("lock").exists());
    }

    #[test]
    fn snapshots_during_writes_are_complete() {
        let dir = Scratch::new();
        let s = dir.slot();
        const SIZE: usize = 65539;
        s.publish(0, &[1; SIZE]).unwrap();
        let barrier = Arc::new(Barrier::new(2));
        std::thread::scope(|threads| {
            let b = barrier.clone();
            let slot = s.clone();
            let writer = threads.spawn(move || {
                b.wait();
                for revision in 2..=16 {
                    slot.publish(revision - 1, &vec![revision as u8; SIZE])
                        .unwrap();
                }
            });
            barrier.wait();
            let mut last = 1;
            for _ in 0..40 {
                let heads = s.candidates().unwrap();
                assert!(heads[0].revision >= last);
                last = heads[0].revision;
                assert_eq!(heads.len(), if last == 1 { 1 } else { 2 });
                for (index, item) in heads.iter().enumerate() {
                    assert_eq!(item.revision, last - index as u64);
                    assert_eq!(item.payload.len(), SIZE);
                    assert!(item.payload.iter().all(|&b| b == item.revision as u8));
                }
            }
            writer.join().unwrap();
        });
        assert_eq!(s.candidates().unwrap()[0].revision, 16);
    }

    #[test]
    fn journal_competing_processes_one_winner() {
        const CHILD: &str = "FOREPLAY_TEST_JOURNAL_CHILD";
        if let Some(path) = std::env::var_os(CHILD) {
            let slot = SaveSlot::in_directory(path, "player-1").unwrap();
            match slot.publish(1, &std::process::id().to_le_bytes()) {
                Ok(2) => println!("journal-won"),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => println!("journal-stale"),
                other => panic!("{other:?}"),
            }
            return;
        }
        let dir = Scratch::new();
        let s = dir.slot();
        s.publish(0, b"base").unwrap();
        // Hold the journal lock across launches so the first child cannot
        // finish before its competitors have even been spawned.
        let held = File::open(s.path("lock")).unwrap();
        held.lock_shared().unwrap();
        let processes: Vec<_> = (0..5)
            .map(|_| {
                Command::new(std::env::current_exe().unwrap())
                    .args(["journal_competing_processes_one_winner", "--nocapture"])
                    .env(CHILD, &s.directory)
                    .stdout(Stdio::piped())
                    .spawn()
                    .unwrap()
            })
            .collect();
        drop(held);
        let mut winners = Vec::new();
        for process in processes {
            let id = process.id();
            let result = process.wait_with_output().unwrap();
            let report = String::from_utf8(result.stdout).unwrap();
            assert!(result.status.success(), "{report}");
            if report.contains("journal-won") {
                winners.push(id);
            } else {
                assert!(report.contains("journal-stale"), "{report}");
            }
        }
        assert_eq!(winners.len(), 1);
        let heads = s.candidates().unwrap();
        assert_eq!(heads[0].payload, winners[0].to_le_bytes());
        assert_eq!(heads[1].payload, b"base");
    }

    #[cfg(unix)]
    #[test]
    fn linked_journal_files_do_not_redirect_publication() {
        let dir = Scratch::new();
        let s = dir.slot();
        s.publish(0, b"safe").unwrap();
        let target = dir.0.join("elsewhere");
        fs::write(&target, b"unrelated").unwrap();
        for path in [s.path("pending"), s.generation(2)] {
            std::os::unix::fs::symlink(&target, &path).unwrap();
            assert_eq!(
                s.publish(1, b"bad").unwrap_err().kind(),
                ErrorKind::InvalidInput
            );
            assert_eq!(fs::read(&target).unwrap(), b"unrelated");
            fs::remove_file(path).unwrap();
        }
    }
}

#[cfg(test)]
mod vfs_tests {
    use super::*;

    #[test]
    fn vfs_save_slot_round_trip_stale_revision_and_validation() {
        assert_eq!(
            VfsSaveSlot::in_memory("..", "slot").unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            VfsSaveSlot::in_memory("app", "NUL").unwrap_err().kind(),
            ErrorKind::InvalidInput
        );

        let mut slot = VfsSaveSlot::in_memory("fernbank", "slot-1").unwrap();
        assert!(slot.candidates().unwrap().is_empty());

        let rev1 = slot.publish(0, b"checkpoint-1").unwrap();
        assert_eq!(rev1, 1);
        assert_eq!(
            slot.publish(0, b"stale").unwrap_err().kind(),
            ErrorKind::AlreadyExists
        );

        let rev2 = slot.publish(1, b"checkpoint-2").unwrap();
        assert_eq!(rev2, 2);
        let rev3 = slot.publish(2, b"checkpoint-3").unwrap();
        assert_eq!(rev3, 3);

        let heads = slot.candidates().unwrap();
        assert_eq!(heads.len(), 2);
        assert_eq!(heads[0].revision, 3);
        assert_eq!(heads[0].payload, b"checkpoint-3");
        assert_eq!(heads[1].revision, 2);
        assert_eq!(heads[1].payload, b"checkpoint-2");

        let oversized = vec![0u8; MAX_PAYLOAD + 1];
        assert_eq!(
            slot.publish(3, &oversized).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }

    #[test]
    fn vfs_save_slot_corruption_fallback_and_quota_enforcement() {
        let mut slot = VfsSaveSlot::in_memory("fernbank", "slot-corrupt").unwrap();
        slot.publish(0, b"good-v1").unwrap();
        slot.publish(1, b"good-v2").unwrap();

        // Corrupt newer generation (revision 2) -> cleanly falls back to revision 1
        let k2 = slot.generation_key(2);
        let mut damaged = slot.storage().read_entry(&k2).unwrap().unwrap();
        damaged[HEADER] ^= 0xFF;
        slot.storage_mut().inject_raw_entry(k2.clone(), damaged);

        let recovered = slot.candidates().unwrap();
        assert_eq!(recovered.len(), 1);
        assert_eq!(recovered[0].revision, 1);
        assert_eq!(recovered[0].payload, b"good-v1");

        // Corrupt both generations -> explicit InvalidData, never silently resets
        let k1 = slot.generation_key(1);
        slot.storage_mut().inject_raw_entry(k1, b"truncated".to_vec());
        assert_eq!(slot.candidates().unwrap_err().kind(), ErrorKind::InvalidData);
        assert_eq!(
            slot.publish(0, b"overwrite").unwrap_err().kind(),
            ErrorKind::InvalidData
        );

        // Quota-bounded storage rejects writes cleanly without losing prior head
        let storage = InMemorySaveStorage::with_quota_bytes(HEADER + 16);
        let mut bounded = VfsSaveSlot::new("fernbank", "quota", storage).unwrap();
        assert_eq!(bounded.publish(0, b"small").unwrap(), 1);
        assert_eq!(
            bounded.publish(1, &[0xAB; 64]).unwrap_err().kind(),
            ErrorKind::WriteZero
        );
        let after = bounded.candidates().unwrap();
        assert_eq!(after.len(), 1);
        assert_eq!(after[0].payload, b"small");
    }

    #[test]
    fn vfs_save_slot_concurrent_shared_backend_allows_exactly_one_winner() {
        let shared: SharedInMemorySaveStorage = Arc::new(Mutex::new(InMemorySaveStorage::new()));
        let barrier = Arc::new(std::sync::Barrier::new(4));
        let results: Vec<io::Result<u64>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4usize)
                .map(|worker_id| {
                    let backend = Arc::clone(&shared);
                    let gate = Arc::clone(&barrier);
                    scope.spawn(move || {
                        let mut slot = VfsSaveSlot::new("fernbank", "shared", backend).unwrap();
                        gate.wait();
                        slot.publish(0, format!("writer-{worker_id}").as_bytes())
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let winners: Vec<u64> = results
            .iter()
            .filter_map(|res| res.as_ref().ok().copied())
            .collect();
        let stale_count = results
            .iter()
            .filter(|res| {
                res.as_ref()
                    .err()
                    .is_some_and(|e| e.kind() == ErrorKind::AlreadyExists)
            })
            .count();

        assert_eq!(winners, vec![1], "exactly one concurrent writer may win rev 1");
        assert_eq!(stale_count, 3, "all losing concurrent writers must see AlreadyExists");

        let observer = VfsSaveSlot::new("fernbank", "shared", shared).unwrap();
        let heads = observer.candidates().unwrap();
        assert_eq!(heads.len(), 1);
        assert_eq!(heads[0].revision, 1);
    }
}
