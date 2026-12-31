// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Deterministic exact-byte reference deny-ledger check for export packages.
//!
//! The ledger is a SHA-256 list of local reference files classified as
//! "no ship" in `docs/persona/super-persona-release-clearance.md`. An export
//! package fails the helper only when a whole file is byte-identical to a
//! ledger entry. This catches exact copies; it is not a proof that a package
//! contains no derived UE/reference content and is not a legal conclusion.

use std::fs;
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::project::SuperPersonaError;

/// Schema tag for `crates/super-persona/data/reference-byte-ledger.json`.
pub const REFERENCE_BYTE_LEDGER_SCHEMA: &str = "foreplay.super-persona.reference-byte-ledger/1";
const BUILTIN_REFERENCE_BYTE_LEDGER_JSON: &str = include_str!("../data/reference-byte-ledger.json");
static BUILTIN_LEDGER: OnceLock<ReferenceByteLedger> = OnceLock::new();

/// One known reference-file digest.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ReferenceByteLedgerEntry {
    /// Lower-case SHA-256 of the exact reference file bytes.
    pub sha256: String,
    /// Exact reference file size in bytes.
    pub bytes: u64,
    /// Coarse names for the evidence groups that supplied this digest. They do
    /// not identify a local path and are not licence classifications.
    #[serde(default)]
    pub source_classes: Vec<String>,
}

/// A validated SHA-256 deny ledger. Entries are kept sorted by digest.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReferenceByteLedger {
    entries: Vec<ReferenceByteLedgerEntry>,
    json_sha256: String,
}

/// One package file matching a ledger digest.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct ReferenceByteMatch {
    /// Package-relative path of the matching file.
    pub path: String,
    /// SHA-256 of the matching file.
    pub sha256: String,
    /// Exact byte size of the matching file.
    pub bytes: u64,
    /// Coarse reference evidence groups for this digest.
    pub source_classes: Vec<String>,
}

/// Deterministic result of audit. `matches` empty means only that no file was
/// byte-identical to a ledger entry in this run.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct ReferenceByteAudit {
    /// Number of package files hashed.
    pub files_checked: usize,
    /// Total bytes hashed across those files.
    pub bytes_checked: u64,
    /// Number of currently loaded deny-ledger digests.
    pub ledger_entries: usize,
    /// SHA-256 of the ledger JSON that produced this audit.
    pub ledger_sha256: String,
    /// Files whose bytes exactly matched a ledger entry, ordered by path.
    pub matches: Vec<ReferenceByteMatch>,
}

impl ReferenceByteAudit {
    /// True when no whole file matched a known reference digest.
    #[must_use]
    pub fn passes(&self) -> bool {
        self.matches.is_empty()
    }
}

impl ReferenceByteLedger {
    /// Parses and validates a ledger JSON document. The document is a data
    /// fixture; no code or paths from it are executed or resolved.
    pub fn from_json_str(json: &str) -> Result<Self, SuperPersonaError> {
        #[derive(Deserialize)]
        struct Wire {
            schema: String,
            entries: Vec<ReferenceByteLedgerEntry>,
        }
        let wire: Wire = serde_json::from_str(json)?;
        if wire.schema != REFERENCE_BYTE_LEDGER_SCHEMA {
            return Err(SuperPersonaError::Validation(format!(
                "unsupported reference-byte ledger schema '{}'",
                wire.schema
            )));
        }
        let mut entries = wire.entries;
        if entries.is_empty() {
            return Err(SuperPersonaError::Validation(
                "reference-byte ledger is empty".to_string(),
            ));
        }
        let mut previous: Option<&str> = None;
        for entry in &entries {
            if entry.sha256.len() != 64
                || !entry
                    .sha256
                    .bytes()
                    .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
            {
                return Err(SuperPersonaError::Validation(format!(
                    "reference-byte ledger entry has an invalid sha256: '{}'",
                    entry.sha256
                )));
            }
            if entry.bytes == 0 {
                return Err(SuperPersonaError::Validation(format!(
                    "reference-byte ledger entry '{}' has zero bytes",
                    entry.sha256
                )));
            }
            if previous.is_some_and(|value| value >= entry.sha256.as_str()) {
                return Err(SuperPersonaError::Validation(
                    "reference-byte ledger entries are not strictly sorted by sha256".to_string(),
                ));
            }
            previous = Some(entry.sha256.as_str());
        }
        entries.sort_by(|left, right| left.sha256.cmp(&right.sha256));
        Ok(Self {
            entries,
            json_sha256: sha256_hex(json.as_bytes()),
        })
    }

    /// SHA-256 of the JSON document from which this ledger was parsed.
    #[must_use]
    pub fn json_sha256(&self) -> &str {
        &self.json_sha256
    }

    /// Number of known reference digests.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the ledger has no entries (a valid ledger never does).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn match_digest(
        &self,
        path: String,
        sha256: String,
        bytes: u64,
    ) -> Option<ReferenceByteMatch> {
        let index = self
            .entries
            .binary_search_by(|entry| entry.sha256.as_str().cmp(&sha256))
            .ok()?;
        let entry = &self.entries[index];
        (entry.bytes == bytes).then(|| ReferenceByteMatch {
            path,
            sha256,
            bytes: entry.bytes,
            source_classes: entry.source_classes.clone(),
        })
    }

    /// Audits in-memory files by exact SHA-256 and byte size. `files` yields a
    /// package-relative path and the bytes to hash.
    pub fn audit_bytes<'a, I>(&self, files: I) -> ReferenceByteAudit
    where
        I: IntoIterator<Item = (String, &'a [u8])>,
    {
        let mut files_checked = 0usize;
        let mut bytes_checked = 0u64;
        let mut matches = Vec::new();
        for (path, bytes) in files {
            files_checked += 1;
            let len = bytes.len() as u64;
            bytes_checked += len;
            let sha256 = sha256_hex(bytes);
            if let Some(found) = self.match_digest(path, sha256, len) {
                matches.push(found);
            }
        }
        matches.sort_by(|left, right| left.path.cmp(&right.path));
        ReferenceByteAudit {
            files_checked,
            bytes_checked,
            ledger_entries: self.entries.len(),
            ledger_sha256: self.json_sha256.clone(),
            matches,
        }
    }

    /// Audits every regular file below `package_dir` by streaming each file
    /// through a single reused 64 KiB buffer. Symlinks are refused so the
    /// caller cannot slip a reference path outside the package into the
    /// comparison. Paths in the receipt are package-relative.
    pub fn audit_directory(
        &self,
        package_dir: &Path,
    ) -> Result<ReferenceByteAudit, SuperPersonaError> {
        const STREAM_BUF_BYTES: usize = 64 * 1024;
        let root = package_dir.canonicalize()?;
        if !root.is_dir() {
            return Err(SuperPersonaError::Validation(
                "reference-byte audit target is not a directory".to_string(),
            ));
        }
        let mut files = Vec::new();
        collect_regular_files(&root, &root, &mut files)?;
        files.sort();
        let mut buf = vec![0u8; STREAM_BUF_BYTES];
        let mut files_checked = 0usize;
        let mut bytes_checked = 0u64;
        let mut matches = Vec::new();
        for file in files {
            let mut reader = fs::File::open(&file)?;
            let mut hasher = Sha256::new();
            let mut file_bytes = 0u64;
            loop {
                let read = match reader.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => n,
                    Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                    Err(err) => return Err(err.into()),
                };
                hasher.update(&buf[..read]);
                file_bytes += read as u64;
            }
            files_checked += 1;
            bytes_checked += file_bytes;
            let sha256 = format!("{:x}", hasher.finalize());
            if let Some(found) = self.match_digest(package_relative(&root, &file), sha256, file_bytes)
            {
                matches.push(found);
            }
        }
        matches.sort_by(|left, right| left.path.cmp(&right.path));
        Ok(ReferenceByteAudit {
            files_checked,
            bytes_checked,
            ledger_entries: self.entries.len(),
            ledger_sha256: self.json_sha256.clone(),
            matches,
        })
    }
}

/// The built-in ledger compiled from `crates/super-persona/data/reference-byte-ledger.json`.
/// The JSON is validated by tests and by this accessor.
#[must_use]
pub fn builtin_reference_byte_ledger() -> &'static ReferenceByteLedger {
    BUILTIN_LEDGER.get_or_init(|| {
        ReferenceByteLedger::from_json_str(BUILTIN_REFERENCE_BYTE_LEDGER_JSON)
            .expect("bundled reference-byte ledger must be valid")
    })
}

/// Convenience wrapper: audit a package directory against the built-in ledger.
pub fn audit_export_package_reference_bytes(
    package_dir: &Path,
) -> Result<ReferenceByteAudit, SuperPersonaError> {
    builtin_reference_byte_ledger().audit_directory(package_dir)
}

/// Enforce the built-in exact-byte deny ledger. This is an engineering gate,
/// not proof about derived content or a legal conclusion.
pub fn enforce_export_package_reference_bytes(
    package_dir: &Path,
) -> Result<ReferenceByteAudit, SuperPersonaError> {
    let audit = audit_export_package_reference_bytes(package_dir)?;
    if audit.passes() {
        return Ok(audit);
    }
    let details = audit
        .matches
        .iter()
        .map(|item| {
            format!(
                "{} (sha256 {}; {})",
                item.path,
                item.sha256,
                item.source_classes.join(",")
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    Err(SuperPersonaError::RightsViolation(format!(
        "export package contains {} file(s) matching known reference-byte ledger entries (exact bytes only): {details}",
        audit.matches.len()
    )))
}

fn collect_regular_files(
    root: &Path,
    dir: &Path,
    out: &mut Vec<PathBuf>,
) -> Result<(), SuperPersonaError> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        let path = entry.path();
        if file_type.is_symlink() {
            return Err(SuperPersonaError::Validation(format!(
                "reference-byte audit refuses symbolic link '{}'",
                package_relative(root, &path)
            )));
        }
        if file_type.is_dir() {
            collect_regular_files(root, &path, out)?;
        } else if file_type.is_file() {
            out.push(path);
        } else {
            return Err(SuperPersonaError::Validation(format!(
                "reference-byte audit refuses non-regular entry '{}'",
                package_relative(root, &path)
            )));
        }
    }
    Ok(())
}

fn package_relative(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_ledger(bytes: &[u8]) -> ReferenceByteLedger {
        let json = format!(
            r#"{{"schema":"{REFERENCE_BYTE_LEDGER_SCHEMA}","entries":[{{"sha256":"{}","bytes":{},"source_classes":["test_reference"]}}]}}"#,
            sha256_hex(bytes),
            bytes.len()
        );
        ReferenceByteLedger::from_json_str(&json).expect("synthetic ledger parses")
    }

    #[test]
    fn exact_reference_bytes_match_and_pass_is_explicitly_not_a_proof() {
        let reference = b"known reference bytes";
        let ledger = synthetic_ledger(reference);
        let audit = ledger.audit_bytes([
            (
                "project/Assets/Hero GLB.glb".to_string(),
                reference.as_slice(),
            ),
            (
                "project/super-persona.project.json".to_string(),
                b"other".as_slice(),
            ),
        ]);
        assert!(!audit.passes());
        assert_eq!(audit.files_checked, 2);
        assert_eq!(audit.matches.len(), 1);
        assert_eq!(audit.matches[0].path, "project/Assets/Hero GLB.glb");
        assert_eq!(audit.matches[0].source_classes, vec!["test_reference"]);
    }

    #[test]
    fn changed_bytes_do_not_match_a_whole_file_digest() {
        let reference = b"known reference bytes";
        let ledger = synthetic_ledger(reference);
        let mut changed = reference.to_vec();
        changed.push(0);
        assert!(
            ledger
                .audit_bytes([("x".to_string(), changed.as_slice())])
                .passes()
        );
        // Limitations: a byte-altered derived copy is outside whole-file equality.
        assert_eq!(ledger.len(), 1);
    }

    #[test]
    fn invalid_ledgers_fail_closed() {
        assert!(ReferenceByteLedger::from_json_str("{}").is_err());
        let wrong = format!(r#"{{"schema":"wrong","entries":[]}}"#);
        assert!(ReferenceByteLedger::from_json_str(&wrong).is_err());
        let unsorted = r#"{"schema":"foreplay.super-persona.reference-byte-ledger/1","entries":[{"sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","bytes":1},{"sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","bytes":1}]}"#;
        assert!(ReferenceByteLedger::from_json_str(unsorted).is_err());
    }

    #[test]
    fn bundled_ledger_is_valid_and_nonempty() {
        let ledger = builtin_reference_byte_ledger();
        assert!(ledger.len() >= 2000);
        assert_eq!(ledger.entries[0].sha256.len(), 64);
        assert_eq!(ledger.json_sha256().len(), 64);
    }

    #[test]
    fn directory_audit_reports_package_relative_match() {
        let reference = b"known directory reference bytes";
        let ledger = synthetic_ledger(reference);
        let dir = std::env::temp_dir().join(format!(
            "super-persona-reference-byte-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("project/Assets")).unwrap();
        fs::write(dir.join("project/Assets/Hero GLB.glb"), reference).unwrap();
        fs::write(dir.join("project/super-persona.project.json"), b"other").unwrap();
        let audit = ledger.audit_directory(&dir).unwrap();
        let _ = fs::remove_dir_all(&dir);
        assert!(!audit.passes());
        assert_eq!(audit.files_checked, 2);
        assert_eq!(audit.matches.len(), 1);
        assert_eq!(audit.matches[0].path, "project/Assets/Hero GLB.glb");
    }

    #[test]
    fn streaming_directory_audit_matches_in_memory_audit_bytes() {
        let small_ref = b"small matched fixture";
        // Larger than the 64 KiB streaming buffer so multiple reads are exercised.
        let large_ref: Vec<u8> = (0..(150 * 1024 + 37))
            .map(|i| ((i * 31 + 17) & 0xff) as u8)
            .collect();
        let other_large: Vec<u8> = (0..(96 * 1024 + 13))
            .map(|i| ((i * 19 + 5) & 0xff) as u8)
            .collect();

        let mut ledger_entries = [
            (sha256_hex(small_ref), small_ref.len(), "small_src"),
            (sha256_hex(&large_ref), large_ref.len(), "large_src"),
        ];
        ledger_entries.sort_by(|a, b| a.0.cmp(&b.0));
        let json = format!(
            r#"{{"schema":"{REFERENCE_BYTE_LEDGER_SCHEMA}","entries":[{{"sha256":"{}","bytes":{},"source_classes":["{}"]}},{{"sha256":"{}","bytes":{},"source_classes":["{}"]}}]}}"#,
            ledger_entries[0].0,
            ledger_entries[0].1,
            ledger_entries[0].2,
            ledger_entries[1].0,
            ledger_entries[1].1,
            ledger_entries[1].2
        );
        let ledger = ReferenceByteLedger::from_json_str(&json).expect("multi-entry ledger parses");

        let dir = std::env::temp_dir().join(format!(
            "super-persona-streaming-parity-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("z_dir")).unwrap();
        fs::create_dir_all(dir.join("a_dir/nested")).unwrap();

        let fixtures: Vec<(&str, &[u8])> = vec![
            ("z_dir/large_match.bin", large_ref.as_slice()),
            ("a_dir/nested/small_match.bin", small_ref.as_slice()),
            ("a_dir/other_large.bin", other_large.as_slice()),
            ("empty.bin", &[]),
        ];
        for (rel, data) in &fixtures {
            fs::write(dir.join(rel), data).unwrap();
        }

        let dir_audit = ledger.audit_directory(&dir).unwrap();
        let _ = fs::remove_dir_all(&dir);
        let mem_audit = ledger.audit_bytes(
            fixtures
                .iter()
                .map(|(rel, data)| ((*rel).to_string(), *data)),
        );
        assert_eq!(dir_audit, mem_audit);
        assert_eq!(dir_audit.files_checked, 4);
        assert_eq!(
            dir_audit.bytes_checked,
            (small_ref.len() + large_ref.len() + other_large.len()) as u64
        );
        assert_eq!(
            dir_audit
                .matches
                .iter()
                .map(|m| m.path.as_str())
                .collect::<Vec<_>>(),
            vec!["a_dir/nested/small_match.bin", "z_dir/large_match.bin"]
        );
    }

    #[test]
    fn optional_local_reference_probe_is_opt_in() {
        // CI never needs the local reference tree. A local evidence run can set
        // SP_REFERENCE_PROBE to one of the hashed files to exercise a real match.
        let Some(probe) = std::env::var_os("SP_REFERENCE_PROBE") else {
            return;
        };
        let dir = std::env::temp_dir().join(format!(
            "super-persona-reference-byte-probe-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let name = Path::new(&probe)
            .file_name()
            .and_then(|value| value.to_str())
            .unwrap_or("probe.glb");
        fs::copy(&probe, dir.join(name)).unwrap();
        let audit = audit_export_package_reference_bytes(&dir).unwrap();
        let _ = fs::remove_dir_all(&dir);
        assert!(
            !audit.passes(),
            "the local reference probe must match the ledger"
        );
    }
}
