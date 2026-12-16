// SPDX-License-Identifier: GPL-3.0-only
//! F9 Deterministic Playtest Bug-Dump (`foreplay-harness::playtest_dump`).
//!
//! Captures bounded O(1) ring buffers of recent deterministic playtest inputs and
//! engine log lines, redacts sensitive settings and OS user-home paths, computes
//! a canonical FNV-1a integrity digest, and writes a versioned JSON bug-dump
//! artifact with deterministic naming and path-traversal protection.
//!
//! Zero `unsafe` code.

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Versioned schema identifier for serialized [`PlaytestBugDump`] artifacts.
pub const PLAYTEST_BUG_DUMP_SCHEMA: &str = "foreplay.playtest_bug_dump/1";

/// Default capacity of [`PlaytestInputRing`]: 5 seconds at 120 Hz.
pub const DEFAULT_INPUT_RING_CAPACITY: usize = 600;

/// Default capacity of [`PlaytestLogRing`].
pub const DEFAULT_LOG_RING_CAPACITY: usize = 256;

/// Replacement token used for redacted secret setting values.
pub const REDACTED_VALUE: &str = "[REDACTED]";

/// Replacement prefix used when redacting OS user-home directory paths.
pub const REDACTED_HOME_PREFIX: &str = "<HOME>";

/// Case-insensitive key substrings whose setting values are always redacted.
const SENSITIVE_KEY_TOKENS: &[&str] = &[
    "token",
    "secret",
    "password",
    "api_key",
    "apikey",
    "auth",
    "cookie",
    "credential",
    "private_key",
    "privatekey",
];

const FNV1A_64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Single deterministic input sample recorded during a playtest tick.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlaytestInputSample {
    pub tick: u64,
    pub buttons: u32,
    pub move_axis: [f32; 3],
    pub look_axis: [f32; 2],
    pub action_tag: Option<String>,
}

/// Bounded O(1) ring buffer storing recent [`PlaytestInputSample`] records in
/// chronological order (oldest first, newest last).
#[derive(Debug, Clone, PartialEq)]
pub struct PlaytestInputRing {
    capacity: usize,
    entries: VecDeque<PlaytestInputSample>,
}

impl Default for PlaytestInputRing {
    fn default() -> Self {
        Self::new(DEFAULT_INPUT_RING_CAPACITY)
    }
}

impl PlaytestInputRing {
    /// Creates an empty input ring with the given maximum capacity.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: VecDeque::with_capacity(capacity),
        }
    }

    /// Appends a sample in O(1) time, evicting the oldest entry when full.
    pub fn push(&mut self, sample: PlaytestInputSample) {
        if self.capacity == 0 {
            return;
        }
        if self.entries.len() == self.capacity {
            let _ = self.entries.pop_front();
        }
        self.entries.push_back(sample);
    }

    /// Drains all buffered samples in deterministic chronological order.
    pub fn drain_chronological(&mut self) -> Vec<PlaytestInputSample> {
        self.entries.drain(..).collect()
    }

    /// Returns a cloned snapshot of all buffered samples in chronological order
    /// without clearing the ring.
    pub fn snapshot_chronological(&self) -> Vec<PlaytestInputSample> {
        self.entries.iter().cloned().collect()
    }

    /// Number of samples currently stored in the ring.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the ring contains no samples.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Maximum number of samples retained by the ring.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Clears all buffered samples.
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Bounded O(1) ring buffer storing recent playtest log lines in chronological order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaytestLogRing {
    capacity: usize,
    entries: VecDeque<String>,
}

impl Default for PlaytestLogRing {
    fn default() -> Self {
        Self::new(DEFAULT_LOG_RING_CAPACITY)
    }
}

impl PlaytestLogRing {
    /// Creates an empty log ring with the given maximum capacity.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: VecDeque::with_capacity(capacity),
        }
    }

    /// Appends a log line in O(1) time, evicting the oldest line when full.
    pub fn push(&mut self, line: impl Into<String>) {
        if self.capacity == 0 {
            return;
        }
        if self.entries.len() == self.capacity {
            let _ = self.entries.pop_front();
        }
        self.entries.push_back(line.into());
    }

    /// Drains all buffered log lines in deterministic chronological order.
    pub fn drain_chronological(&mut self) -> Vec<String> {
        self.entries.drain(..).collect()
    }

    /// Returns a cloned snapshot of all buffered log lines in chronological order
    /// without clearing the ring.
    pub fn snapshot_chronological(&self) -> Vec<String> {
        self.entries.iter().cloned().collect()
    }

    /// Number of log lines currently stored in the ring.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the ring contains no log lines.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Maximum number of log lines retained by the ring.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Clears all buffered log lines.
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Returns `true` if `key` matches any sensitive credential/secret pattern.
fn is_sensitive_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    SENSITIVE_KEY_TOKENS
        .iter()
        .any(|needle| lower.contains(needle))
}

/// Returns `true` if `b` terminates a username segment in a filesystem path.
fn is_path_segment_delimiter(b: u8) -> bool {
    matches!(
        b,
        b'/' | b'\\' | b' ' | b'\t' | b'\n' | b'\r' | b'"' | b'\'' | b';' | b',' | b')' | b']'
    )
}

/// Redacts OS user-home absolute path prefixes (`/Users/<name>`, `/home/<name>`,
/// and `<Drive>:\Users\<name>` / `<Drive>:/Users/<name>`) anywhere in `input`.
pub fn redact_home_paths(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;

    while i < bytes.len() {
        let rest = &input[i..];

        // Unix / macOS prefixes: `/Users/<user>` or `/home/<user>`
        if let Some(prefix_len) = unix_home_prefix_len(rest) {
            let user_start = i + prefix_len;
            let mut user_end = user_start;
            while user_end < bytes.len() && !is_path_segment_delimiter(bytes[user_end]) {
                user_end += 1;
            }
            out.push_str(REDACTED_HOME_PREFIX);
            i = user_end;
            continue;
        }

        // Windows prefixes: `C:\Users\<user>` or `C:/Users/<user>` (case-insensitive)
        if let Some(prefix_len) = windows_home_prefix_len(rest) {
            let user_start = i + prefix_len;
            let mut user_end = user_start;
            while user_end < bytes.len() && !is_path_segment_delimiter(bytes[user_end]) {
                user_end += 1;
            }
            out.push_str(REDACTED_HOME_PREFIX);
            i = user_end;
            continue;
        }

        // Advance by one UTF-8 scalar value.
        let ch = rest.chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn unix_home_prefix_len(rest: &str) -> Option<usize> {
    if rest.starts_with("/Users/") {
        Some("/Users/".len())
    } else if rest.starts_with("/home/") {
        Some("/home/".len())
    } else {
        None
    }
}

fn windows_home_prefix_len(rest: &str) -> Option<usize> {
    let b = rest.as_bytes();
    // Needs at least `<Drive>:\Users\` (9 bytes)
    if b.len() < 9 || !b[0].is_ascii_alphabetic() || b[1] != b':' {
        return None;
    }
    let sep1 = b[2];
    let sep2 = b[8];
    if (sep1 == b'\\' || sep1 == b'/')
        && (sep2 == b'\\' || sep2 == b'/')
        && b[3..8].eq_ignore_ascii_case(b"users")
    {
        Some(9)
    } else {
        None
    }
}

/// Redacts sensitive settings by key name and strips OS user-home path prefixes
/// from all remaining setting values.
pub fn redact_sensitive_settings(raw: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    raw.iter()
        .map(|(k, v)| {
            let sanitized = if is_sensitive_key(k) {
                REDACTED_VALUE.to_owned()
            } else {
                redact_home_paths(v)
            };
            (k.clone(), sanitized)
        })
        .collect()
}

/// Versioned, integrity-verified deterministic playtest bug-dump payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlaytestBugDump {
    pub schema: String,
    pub profile: String,
    pub scene_id: String,
    pub seed: u64,
    pub rules_version: String,
    pub sim_tick: u64,
    pub state_digest_hex: String,
    pub recent_inputs: Vec<PlaytestInputSample>,
    pub recent_logs: Vec<String>,
    pub settings: BTreeMap<String, String>,
    pub dump_fnv1a: u64,
}

impl PlaytestBugDump {
    /// Constructs a new [`PlaytestBugDump`], automatically redacting `raw_settings`
    /// and computing the canonical [`Self::dump_fnv1a`] integrity digest.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        profile: impl Into<String>,
        scene_id: impl Into<String>,
        seed: u64,
        rules_version: impl Into<String>,
        sim_tick: u64,
        state_digest_hex: impl Into<String>,
        recent_inputs: Vec<PlaytestInputSample>,
        recent_logs: Vec<String>,
        raw_settings: &BTreeMap<String, String>,
    ) -> Self {
        let mut dump = Self {
            schema: PLAYTEST_BUG_DUMP_SCHEMA.to_owned(),
            profile: profile.into(),
            scene_id: scene_id.into(),
            seed,
            rules_version: rules_version.into(),
            sim_tick,
            state_digest_hex: state_digest_hex.into(),
            recent_inputs,
            recent_logs,
            settings: redact_sensitive_settings(raw_settings),
            dump_fnv1a: 0,
        };
        dump.dump_fnv1a = dump.compute_fnv1a();
        dump
    }

    /// Computes the canonical 64-bit FNV-1a digest over all payload fields
    /// (excluding `dump_fnv1a`).
    pub fn compute_fnv1a(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_str(&self.schema);
        h.write_str(&self.profile);
        h.write_str(&self.scene_id);
        h.write_u64(self.seed);
        h.write_str(&self.rules_version);
        h.write_u64(self.sim_tick);
        h.write_str(&self.state_digest_hex);

        h.write_u64(self.recent_inputs.len() as u64);
        for sample in &self.recent_inputs {
            h.write_u64(sample.tick);
            h.write_u32(sample.buttons);
            for axis in sample.move_axis {
                h.write_f32(axis);
            }
            for axis in sample.look_axis {
                h.write_f32(axis);
            }
            match &sample.action_tag {
                Some(tag) => {
                    h.write_u8(1);
                    h.write_str(tag);
                }
                None => h.write_u8(0),
            }
        }

        h.write_u64(self.recent_logs.len() as u64);
        for line in &self.recent_logs {
            h.write_str(line);
        }

        h.write_u64(self.settings.len() as u64);
        for (k, v) in &self.settings {
            h.write_str(k);
            h.write_str(v);
        }

        h.finish()
    }

    /// Verifies that the schema matches [`PLAYTEST_BUG_DUMP_SCHEMA`] and that
    /// [`Self::dump_fnv1a`] matches [`Self::compute_fnv1a`].
    pub fn verify_integrity(&self) -> bool {
        self.schema == PLAYTEST_BUG_DUMP_SCHEMA && self.dump_fnv1a == self.compute_fnv1a()
    }

    /// Serializes this bug dump to pretty-printed JSON.
    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self)
            .map_err(|err| format!("failed to serialize playtest bug dump: {err}"))
    }

    /// Deserializes a bug dump from JSON.
    pub fn from_json(json: &str) -> Result<Self, String> {
        serde_json::from_str(json)
            .map_err(|err| format!("failed to deserialize playtest bug dump: {err}"))
    }

    /// Builds the deterministic filename `bugdump_<profile>_t<tick>_<digest>.json`
    /// while rejecting unsafe or path-traversal segments.
    pub fn deterministic_filename(&self) -> Result<String, String> {
        validate_filename_segment("profile", &self.profile)?;
        validate_filename_segment("state_digest_hex", &self.state_digest_hex)?;

        let filename = format!(
            "bugdump_{}_t{}_{}.json",
            self.profile, self.sim_tick, self.state_digest_hex
        );

        let mut components = Path::new(&filename).components();
        match (components.next(), components.next()) {
            (Some(Component::Normal(_)), None) => Ok(filename),
            _ => Err(format!("unsafe bug-dump filename generated: {filename:?}")),
        }
    }

    /// Writes the bug dump JSON to `dir/bugdump_<profile>_t<tick>_<digest>.json`
    /// with path-traversal protection and integrity verification.
    pub fn write_to_dir(&self, dir: &Path) -> Result<PathBuf, String> {
        if dir.as_os_str().is_empty() {
            return Err("output directory path must not be empty".to_owned());
        }
        if !self.verify_integrity() {
            return Err("playtest bug dump failed integrity verification".to_owned());
        }

        let filename = self.deterministic_filename()?;
        let out_path = dir.join(&filename);
        if out_path.parent() != Some(dir) {
            return Err(format!(
                "refusing to write outside target directory: {}",
                out_path.display()
            ));
        }

        fs::create_dir_all(dir).map_err(|err| {
            format!(
                "failed to create bug-dump directory {}: {err}",
                dir.display()
            )
        })?;

        let json = self.to_json()?;
        fs::write(&out_path, json).map_err(|err| {
            format!(
                "failed to write bug-dump file {}: {err}",
                out_path.display()
            )
        })?;

        Ok(out_path)
    }
}

fn validate_filename_segment(field: &str, value: &str) -> Result<(), String> {
    if value.is_empty() {
        return Err(format!("{field} must not be empty"));
    }
    if value.len() > 64 {
        return Err(format!("{field} exceeds maximum filename segment length"));
    }
    if value.contains("..")
        || value.contains('/')
        || value.contains('\\')
        || value.contains('\0')
        || !value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(format!(
            "{field} contains unsafe path characters: {value:?}"
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct Fnv1a64(u64);

impl Fnv1a64 {
    const fn new() -> Self {
        Self(FNV1A_64_OFFSET)
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(FNV1A_64_PRIME);
        }
    }

    fn write_u8(&mut self, value: u8) {
        self.write_bytes(&[value]);
    }

    fn write_u32(&mut self, value: u32) {
        self.write_bytes(&value.to_le_bytes());
    }

    fn write_u64(&mut self, value: u64) {
        self.write_bytes(&value.to_le_bytes());
    }

    fn write_f32(&mut self, value: f32) {
        let normalized = if value == 0.0 { 0.0_f32 } else { value };
        self.write_u32(normalized.to_bits());
    }

    fn write_str(&mut self, value: &str) {
        self.write_u64(value.len() as u64);
        self.write_bytes(value.as_bytes());
    }

    const fn finish(self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_at(tick: u64) -> PlaytestInputSample {
        PlaytestInputSample {
            tick,
            buttons: (tick as u32) & 0x0f,
            move_axis: [0.5, 0.0, -1.0],
            look_axis: [0.25, -0.125],
            action_tag: if tick.is_multiple_of(2) {
                Some(format!("act_{tick}"))
            } else {
                None
            },
        }
    }

    fn make_sample_dump() -> PlaytestBugDump {
        let mut settings = BTreeMap::new();
        settings.insert("graphics.vsync".to_owned(), "true".to_owned());
        settings.insert("auth_token".to_owned(), "super-secret-value".to_owned());
        settings.insert(
            "cache.dir".to_owned(),
            "/Users/alice/Library/Caches/foreplay".to_owned(),
        );

        PlaytestBugDump::new(
            "fernbank_dev",
            "village_square",
            0xDEAD_BEEF_CAFE_BABEu64,
            "rules.v1.2",
            1440,
            "9f86d081884c7d65",
            vec![sample_at(1438), sample_at(1439), sample_at(1440)],
            vec![
                "tick=1439 entered village_square".to_owned(),
                "tick=1440 F9 bug dump triggered".to_owned(),
            ],
            &settings,
        )
    }

    #[test]
    fn input_and_log_rings_wrap_chronologically() {
        let mut input_ring = PlaytestInputRing::new(4);
        for tick in 10..20 {
            input_ring.push(sample_at(tick));
        }
        assert_eq!(input_ring.len(), 4);
        assert_eq!(input_ring.capacity(), 4);

        let snap_ticks: Vec<u64> = input_ring
            .snapshot_chronological()
            .into_iter()
            .map(|s| s.tick)
            .collect();
        assert_eq!(snap_ticks, vec![16, 17, 18, 19]);

        let drained_ticks: Vec<u64> = input_ring
            .drain_chronological()
            .into_iter()
            .map(|s| s.tick)
            .collect();
        assert_eq!(drained_ticks, vec![16, 17, 18, 19]);
        assert!(input_ring.is_empty());

        let mut log_ring = PlaytestLogRing::new(3);
        for idx in 0..6 {
            log_ring.push(format!("line-{idx}"));
        }
        assert_eq!(log_ring.len(), 3);
        assert_eq!(
            log_ring.drain_chronological(),
            vec!["line-3", "line-4", "line-5"]
        );
        assert!(log_ring.is_empty());
    }

    #[test]
    fn redact_sensitive_settings_strips_secrets_and_home_paths() {
        let mut raw = BTreeMap::new();
        raw.insert("session_token".to_owned(), "tok_123".to_owned());
        raw.insert("CLIENT_SECRET".to_owned(), "sec_456".to_owned());
        raw.insert("db.password".to_owned(), "hunter2".to_owned());
        raw.insert("openai_api_key".to_owned(), "sk-live".to_owned());
        raw.insert("oauth_header".to_owned(), "Bearer xyz".to_owned());
        raw.insert("session_cookie".to_owned(), "sid=abc".to_owned());
        raw.insert("aws_credential_id".to_owned(), "AKIA...".to_owned());
        raw.insert("tls_private_key".to_owned(), "-----BEGIN".to_owned());
        raw.insert(
            "mac_path".to_owned(),
            "/Users/alice/Projects/fp-engine/saves".to_owned(),
        );
        raw.insert(
            "linux_path".to_owned(),
            "/home/bob/.local/share/foreplay".to_owned(),
        );
        raw.insert(
            "win_path".to_owned(),
            r"C:\Users\carol\AppData\Local\Foreplay".to_owned(),
        );
        raw.insert("render.msaa".to_owned(), "4x".to_owned());

        let redacted = redact_sensitive_settings(&raw);
        for sensitive_key in [
            "session_token",
            "CLIENT_SECRET",
            "db.password",
            "openai_api_key",
            "oauth_header",
            "session_cookie",
            "aws_credential_id",
            "tls_private_key",
        ] {
            assert_eq!(
                redacted.get(sensitive_key).map(String::as_str),
                Some(REDACTED_VALUE),
                "expected {sensitive_key} to be redacted"
            );
        }

        assert_eq!(
            redacted.get("mac_path").map(String::as_str),
            Some("<HOME>/Projects/fp-engine/saves")
        );
        assert_eq!(
            redacted.get("linux_path").map(String::as_str),
            Some("<HOME>/.local/share/foreplay")
        );
        assert_eq!(
            redacted.get("win_path").map(String::as_str),
            Some(r"<HOME>\AppData\Local\Foreplay")
        );
        assert_eq!(redacted.get("render.msaa").map(String::as_str), Some("4x"));
    }

    #[test]
    fn fnv1a_integrity_verifies_and_detects_tampering() {
        let dump = make_sample_dump();
        assert!(dump.verify_integrity());
        assert_ne!(dump.dump_fnv1a, 0);

        let mut tampered_tick = dump.clone();
        tampered_tick.sim_tick += 1;
        assert!(!tampered_tick.verify_integrity());

        let mut tampered_log = dump.clone();
        tampered_log.recent_logs.push("injected".to_owned());
        assert!(!tampered_log.verify_integrity());

        let mut tampered_schema = dump.clone();
        tampered_schema.schema = "foreplay.playtest_bug_dump/999".to_owned();
        tampered_schema.dump_fnv1a = tampered_schema.compute_fnv1a();
        assert!(!tampered_schema.verify_integrity());
    }

    #[test]
    fn json_round_trip_preserves_payload_and_integrity() {
        let dump = make_sample_dump();
        let json = dump.to_json().expect("serialize dump");
        let parsed = PlaytestBugDump::from_json(&json).expect("deserialize dump");

        assert_eq!(parsed, dump);
        assert!(parsed.verify_integrity());
        assert_eq!(
            parsed.settings.get("auth_token").map(String::as_str),
            Some(REDACTED_VALUE)
        );
        assert_eq!(
            parsed.settings.get("cache.dir").map(String::as_str),
            Some("<HOME>/Library/Caches/foreplay")
        );
    }

    #[test]
    fn write_to_dir_creates_deterministic_file_and_blocks_traversal() {
        let dump = make_sample_dump();
        let temp_dir = std::env::temp_dir().join(format!(
            "foreplay_playtest_dump_test_{}_{}",
            std::process::id(),
            dump.dump_fnv1a
        ));
        let _ = fs::remove_dir_all(&temp_dir);

        let written_path = dump
            .write_to_dir(&temp_dir)
            .expect("write bug dump to tempdir");
        assert_eq!(
            written_path.file_name().and_then(|s| s.to_str()),
            Some("bugdump_fernbank_dev_t1440_9f86d081884c7d65.json")
        );

        let content = fs::read_to_string(&written_path).expect("read written bug dump");
        let loaded = PlaytestBugDump::from_json(&content).expect("parse written bug dump");
        assert_eq!(loaded, dump);
        assert!(loaded.verify_integrity());

        // Path-traversal protection on profile and state_digest_hex
        let bad_profile = PlaytestBugDump::new(
            "../escape",
            "scene",
            1,
            "v1",
            10,
            "abcd1234",
            Vec::new(),
            Vec::new(),
            &BTreeMap::new(),
        );
        assert!(bad_profile.write_to_dir(&temp_dir).is_err());

        let bad_digest = PlaytestBugDump::new(
            "ok_profile",
            "scene",
            1,
            "v1",
            10,
            "dead/beef",
            Vec::new(),
            Vec::new(),
            &BTreeMap::new(),
        );
        assert!(bad_digest.write_to_dir(&temp_dir).is_err());

        let _ = fs::remove_dir_all(&temp_dir);
    }
}
