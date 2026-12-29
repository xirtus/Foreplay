// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]
//! Batch UE 5.8 `OracleTrace` Directory Diff Runner (`foreplay-porthost::hyper_batch_oracle`).
//!
//! Deterministically compares directories (or in-memory maps) of expected UE 5.8
//! [`OracleTrace`] JSON recordings against Rust actual [`OracleTrace`] outputs using
//! [`foreplay_ir::oracle_trace::diff_traces`].
//!
//! # Guarantees
//! - **Zero `unsafe`**, **zero `HashMap`/`HashSet`** (`BTreeMap`/`BTreeSet` everywhere).
//! - **Strictly read-only** on `expected_dir`, `actual_dir`, and `parity.json`.
//! - **Exact 0-ULP default** ([`BatchDiffTolerance::EXACT`]) with optional absolute,
//!   relative, and tick-window tolerances.
//! - **Deterministic canonical JSON** and 64-bit FNV-1a `report_digest`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::{Component, Path, PathBuf};

use foreplay_ir::oracle_trace::{OracleDivergence, OracleTolerance, OracleTrace, diff_traces};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Canonical schema version for [`HyperBatchOracleReport`] payloads.
pub const HYPER_BATCH_ORACLE_SCHEMA_VERSION: u32 = 1;

const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
fn fnv1a_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

#[inline]
fn fnv1a_u64(hash: u64, value: u64) -> u64 {
    fnv1a_bytes(hash, &value.to_le_bytes())
}

#[inline]
fn fnv1a_u32(hash: u64, value: u32) -> u64 {
    fnv1a_bytes(hash, &value.to_le_bytes())
}

#[inline]
fn fnv1a_str(hash: u64, s: &str) -> u64 {
    let hash = fnv1a_u64(hash, s.len() as u64);
    fnv1a_bytes(hash, s.as_bytes())
}

#[inline]
fn fnv1a_opt_u64(hash: u64, value: Option<u64>) -> u64 {
    match value {
        Some(v) => {
            let hash = fnv1a_bytes(hash, &[1]);
            fnv1a_u64(hash, v)
        }
        None => fnv1a_bytes(hash, &[0]),
    }
}

#[inline]
fn fnv1a_opt_str(hash: u64, value: Option<&str>) -> u64 {
    match value {
        Some(s) => {
            let hash = fnv1a_bytes(hash, &[1]);
            fnv1a_str(hash, s)
        }
        None => fnv1a_bytes(hash, &[0]),
    }
}

#[inline]
fn canonical_f64(value: f64) -> f64 {
    if value == 0.0 { 0.0 } else { value }
}

#[inline]
fn canonical_f64_bits(value: f64) -> u64 {
    if value == 0.0 {
        0.0_f64.to_bits()
    } else if value.is_nan() {
        0x7ff8_0000_0000_0000
    } else {
        value.to_bits()
    }
}

/// Errors returned by batch directory comparison, read-only `parity.json` inspection,
/// or output-path safety validation.
#[derive(Debug, Error)]
pub enum BatchOracleError {
    #[error("invalid batch diff tolerance: {message}")]
    InvalidTolerance { message: String },
    #[error("path '{path}' is not a directory")]
    NotADirectory { path: PathBuf },
    #[error("I/O error at '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse JSON at '{path}': {message}")]
    Json { path: PathBuf, message: String },
    #[error("refusing to write report output to protected parity ledger path '{path}'")]
    ForbiddenOutputPath { path: PathBuf },
}

/// Comparison tolerances for batch `OracleTrace` diffing.
///
/// Defaults to [`BatchDiffTolerance::EXACT`] (0-ULP bit equality after `-0.0`
/// canonicalization, exact per-frame `state_digest`, and `tick_window = 0`).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct BatchDiffTolerance {
    /// Maximum allowed absolute difference between matching scalar measurements.
    pub abs_tol: f64,
    /// Maximum allowed relative difference (`|a - b| <= abs_tol + rel_tol * max(|a|, |b|)`).
    pub rel_tol: f64,
    /// Maximum allowed absolute tick drift (`|expected.tick - actual.tick|`).
    #[serde(default)]
    pub tick_window: u64,
}

impl Default for BatchDiffTolerance {
    fn default() -> Self {
        Self::EXACT
    }
}

impl PartialEq for BatchDiffTolerance {
    fn eq(&self, other: &Self) -> bool {
        canonical_f64_bits(self.abs_tol) == canonical_f64_bits(other.abs_tol)
            && canonical_f64_bits(self.rel_tol) == canonical_f64_bits(other.rel_tol)
            && self.tick_window == other.tick_window
    }
}

impl Eq for BatchDiffTolerance {}

impl BatchDiffTolerance {
    /// Strict 0-ULP zero-tolerance mode (`abs_tol = 0.0`, `rel_tol = 0.0`, `tick_window = 0`).
    pub const EXACT: Self = Self {
        abs_tol: 0.0,
        rel_tol: 0.0,
        tick_window: 0,
    };

    /// Creates a tolerance with explicit absolute and relative scalar bounds.
    #[must_use]
    pub const fn new(abs_tol: f64, rel_tol: f64) -> Self {
        Self {
            abs_tol,
            rel_tol,
            tick_window: 0,
        }
    }

    /// Sets the absolute scalar tolerance.
    #[must_use]
    pub const fn with_abs_tol(mut self, abs_tol: f64) -> Self {
        self.abs_tol = abs_tol;
        self
    }

    /// Sets the relative scalar tolerance.
    #[must_use]
    pub const fn with_rel_tol(mut self, rel_tol: f64) -> Self {
        self.rel_tol = rel_tol;
        self
    }

    /// Sets the allowed tick drift window.
    #[must_use]
    pub const fn with_tick_window(mut self, tick_window: u64) -> Self {
        self.tick_window = tick_window;
        self
    }

    /// Returns `true` when scalar comparison is strict 0-ULP (`abs_tol == 0.0 && rel_tol == 0.0`).
    #[must_use]
    pub fn is_strict(&self) -> bool {
        self.abs_tol == 0.0 && self.rel_tol == 0.0
    }

    /// Validates that both float tolerances are finite and non-negative.
    pub fn validate(&self) -> Result<(), BatchOracleError> {
        if !self.abs_tol.is_finite() || self.abs_tol < 0.0 {
            return Err(BatchOracleError::InvalidTolerance {
                message: format!("abs_tol must be finite and >= 0.0, got {}", self.abs_tol),
            });
        }
        if !self.rel_tol.is_finite() || self.rel_tol < 0.0 {
            return Err(BatchOracleError::InvalidTolerance {
                message: format!("rel_tol must be finite and >= 0.0, got {}", self.rel_tol),
            });
        }
        Ok(())
    }

    /// Converts to [`foreplay_ir::oracle_trace::OracleTolerance`].
    #[must_use]
    pub const fn to_oracle_tolerance(&self) -> OracleTolerance {
        OracleTolerance {
            scalar_abs_eps: self.abs_tol,
            tick_window: self.tick_window,
        }
    }
}

impl From<&BatchDiffTolerance> for BatchDiffTolerance {
    fn from(value: &BatchDiffTolerance) -> Self {
        *value
    }
}

impl From<OracleTolerance> for BatchDiffTolerance {
    fn from(value: OracleTolerance) -> Self {
        Self {
            abs_tol: value.scalar_abs_eps,
            rel_tol: 0.0,
            tick_window: value.tick_window,
        }
    }
}

impl From<&OracleTolerance> for BatchDiffTolerance {
    fn from(value: &OracleTolerance) -> Self {
        Self::from(*value)
    }
}

impl From<BatchDiffTolerance> for OracleTolerance {
    fn from(value: BatchDiffTolerance) -> Self {
        value.to_oracle_tolerance()
    }
}

impl From<&BatchDiffTolerance> for OracleTolerance {
    fn from(value: &BatchDiffTolerance) -> Self {
        value.to_oracle_tolerance()
    }
}

/// Classification for a single trace file compared across expected and actual directories.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceComparisonStatus {
    Passed,
    Diverged,
    MissingActual,
    ExtraActual,
    ParseError,
}

impl TraceComparisonStatus {
    /// Stable lowercase identifier for deterministic hashing and human summaries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Passed => "passed",
            Self::Diverged => "diverged",
            Self::MissingActual => "missing_actual",
            Self::ExtraActual => "extra_actual",
            Self::ParseError => "parse_error",
        }
    }
}

impl fmt::Display for TraceComparisonStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Per-trace comparison outcome in a [`HyperBatchOracleReport`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceComparisonEntry {
    pub sheet_id: String,
    pub relative_path: String,
    pub status: TraceComparisonStatus,
    pub expected_digest: Option<u64>,
    pub actual_digest: Option<u64>,
    pub divergence_count: usize,
    pub first_divergence: Option<String>,
    pub error: Option<String>,
}

/// Deterministic batch comparison report across UE 5.8 expected and Rust actual traces.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HyperBatchOracleReport {
    pub schema_version: u32,
    pub expected_count: usize,
    pub actual_count: usize,
    pub passed: usize,
    pub diverged: usize,
    pub missing_actual: usize,
    pub extra_actual: usize,
    pub parse_errors: usize,
    /// Sheet IDs whose UE 5.8 expected trace matched the Rust actual trace (`Passed`).
    /// Strictly a read-only report field — never mutates `parity.json`.
    pub parity_candidates: Vec<String>,
    pub entries: Vec<TraceComparisonEntry>,
    pub report_digest: u64,
}

impl HyperBatchOracleReport {
    /// Returns `true` iff at least one expected trace was compared and every entry passed
    /// with zero divergences, missing/extra traces, or parse errors.
    #[must_use]
    pub fn all_passed(&self) -> bool {
        self.expected_count > 0
            && self.diverged == 0
            && self.missing_actual == 0
            && self.extra_actual == 0
            && self.parse_errors == 0
    }

    /// Computes a deterministic 64-bit FNV-1a digest over all report fields (excluding `report_digest`).
    #[must_use]
    pub fn compute_report_digest(&self) -> u64 {
        let mut h = FNV1A_OFFSET_BASIS;
        h = fnv1a_u32(h, self.schema_version);
        h = fnv1a_u64(h, self.expected_count as u64);
        h = fnv1a_u64(h, self.actual_count as u64);
        h = fnv1a_u64(h, self.passed as u64);
        h = fnv1a_u64(h, self.diverged as u64);
        h = fnv1a_u64(h, self.missing_actual as u64);
        h = fnv1a_u64(h, self.extra_actual as u64);
        h = fnv1a_u64(h, self.parse_errors as u64);

        let candidates: BTreeSet<&str> = self
            .parity_candidates
            .iter()
            .map(String::as_str)
            .collect();
        h = fnv1a_u64(h, candidates.len() as u64);
        for candidate in candidates {
            h = fnv1a_str(h, candidate);
        }

        let mut sorted_entries: Vec<&TraceComparisonEntry> = self.entries.iter().collect();
        sorted_entries.sort_by(|a, b| {
            a.relative_path
                .cmp(&b.relative_path)
                .then_with(|| a.sheet_id.cmp(&b.sheet_id))
        });

        h = fnv1a_u64(h, sorted_entries.len() as u64);
        for entry in sorted_entries {
            h = fnv1a_str(h, &entry.sheet_id);
            h = fnv1a_str(h, &entry.relative_path);
            h = fnv1a_str(h, entry.status.as_str());
            h = fnv1a_opt_u64(h, entry.expected_digest);
            h = fnv1a_opt_u64(h, entry.actual_digest);
            h = fnv1a_u64(h, entry.divergence_count as u64);
            h = fnv1a_opt_str(h, entry.first_divergence.as_deref());
            h = fnv1a_opt_str(h, entry.error.as_deref());
        }
        h
    }

    /// Serializes this report to deterministic canonical JSON with sorted entries and
    /// deduplicated sorted `parity_candidates`.
    pub fn to_canonical_json(&self) -> Result<String, serde_json::Error> {
        let mut canonical = self.clone();
        canonical.entries.sort_by(|a, b| {
            a.relative_path
                .cmp(&b.relative_path)
                .then_with(|| a.sheet_id.cmp(&b.sheet_id))
        });
        let deduped: BTreeSet<String> = canonical.parity_candidates.into_iter().collect();
        canonical.parity_candidates = deduped.into_iter().collect();
        canonical.report_digest = canonical.compute_report_digest();
        serde_json::to_string(&canonical)
    }
}

/// Read-only summary cross-referencing `parity.json` rows against a [`HyperBatchOracleReport`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParityCoverageSummary {
    pub total_rows: usize,
    pub matched_passed: usize,
    pub waiting_for_recordings: usize,
    pub matched_rows: Vec<String>,
    pub waiting_rows: Vec<String>,
    pub unmatched_passed_candidates: Vec<String>,
}

fn format_oracle_divergence(div: &OracleDivergence) -> String {
    format!(
        "tick {} {}: expected={} actual={}",
        div.tick, div.field_path, div.expected, div.actual
    )
}

fn infer_sheet_id_from_path(rel_path: &str) -> String {
    let file_name = rel_path.rsplit('/').next().unwrap_or(rel_path);
    let stem = file_name.strip_suffix(".json").unwrap_or(file_name);
    if stem.is_empty() {
        rel_path.to_string()
    } else {
        stem.to_string()
    }
}

/// Counts every divergence between `expected` and `actual` under `tol`, returning
/// `(divergence_count, first_divergence_formatted)`.
fn collect_trace_divergences(
    expected: &OracleTrace,
    actual: &OracleTrace,
    tol: BatchDiffTolerance,
) -> (usize, Option<String>) {
    let mut count = 0_usize;
    let mut first: Option<String> = None;

    let mut record = |tick: u64, field_path: String, exp: String, act: String| {
        count += 1;
        if first.is_none() {
            first = Some(format!(
                "tick {tick} {field_path}: expected={exp} actual={act}"
            ));
        }
    };

    if let Err(err) = tol.validate() {
        record(
            0,
            "tolerance".to_string(),
            "finite >= 0.0".to_string(),
            err.to_string(),
        );
        return (count, first);
    }

    if expected.schema_version != actual.schema_version {
        record(
            0,
            "schema_version".to_string(),
            expected.schema_version.to_string(),
            actual.schema_version.to_string(),
        );
    }
    if expected.sheet_id != actual.sheet_id {
        record(
            0,
            "sheet_id".to_string(),
            expected.sheet_id.clone(),
            actual.sheet_id.clone(),
        );
    }
    if expected.hz != actual.hz {
        record(
            0,
            "hz".to_string(),
            expected.hz.to_string(),
            actual.hz.to_string(),
        );
    }

    let strict = tol.is_strict();
    let common_len = expected.frames.len().min(actual.frames.len());

    for idx in 0..common_len {
        let exp = &expected.frames[idx];
        let act = &actual.frames[idx];

        // 1. Non-finite rejection on both traces.
        for (k, &v) in &exp.scalars {
            if !v.is_finite() {
                record(
                    exp.tick,
                    format!("scalars.{k}"),
                    format!("{v}"),
                    "finite".to_string(),
                );
            }
        }
        for (k, &v) in &act.scalars {
            if !v.is_finite() {
                record(
                    exp.tick,
                    format!("scalars.{k}"),
                    "finite".to_string(),
                    format!("{v}"),
                );
            }
        }

        // 2. Tick alignment.
        if exp.tick.abs_diff(act.tick) > tol.tick_window {
            record(
                exp.tick,
                "tick".to_string(),
                exp.tick.to_string(),
                act.tick.to_string(),
            );
        }

        // 3. Exact state digest parity in strict 0-ULP mode.
        if strict && exp.state_digest != act.state_digest {
            record(
                exp.tick,
                "state_digest".to_string(),
                format!("{:#018x}", exp.state_digest),
                format!("{:#018x}", act.state_digest),
            );
        }

        // 4. Scalar comparison across sorted key union.
        let scalar_keys: BTreeSet<&str> = exp
            .scalars
            .keys()
            .chain(act.scalars.keys())
            .map(String::as_str)
            .collect();
        for key in scalar_keys {
            match (exp.scalars.get(key), act.scalars.get(key)) {
                (Some(&ev), Some(&av)) => {
                    if ev.is_finite() && av.is_finite() {
                        let ev_c = canonical_f64(ev);
                        let av_c = canonical_f64(av);
                        let diverged = if strict {
                            ev_c.to_bits() != av_c.to_bits()
                        } else {
                            let delta = (ev_c - av_c).abs();
                            let scale = ev_c.abs().max(av_c.abs());
                            let bound = tol.abs_tol + tol.rel_tol * scale;
                            delta > bound
                        };
                        if diverged {
                            record(
                                exp.tick,
                                format!("scalars.{key}"),
                                format!("{ev_c}"),
                                format!("{av_c}"),
                            );
                        }
                    }
                }
                (Some(&ev), None) => {
                    record(
                        exp.tick,
                        format!("scalars.{key}"),
                        format!("{ev}"),
                        "<missing>".to_string(),
                    );
                }
                (None, Some(&av)) => {
                    record(
                        exp.tick,
                        format!("scalars.{key}"),
                        "<missing>".to_string(),
                        format!("{av}"),
                    );
                }
                (None, None) => {}
            }
        }

        // 5. Exact counter comparison.
        let counter_keys: BTreeSet<&str> = exp
            .counters
            .keys()
            .chain(act.counters.keys())
            .map(String::as_str)
            .collect();
        for key in counter_keys {
            match (exp.counters.get(key), act.counters.get(key)) {
                (Some(&ev), Some(&av)) if ev == av => {}
                (Some(&ev), Some(&av)) => {
                    record(
                        exp.tick,
                        format!("counters.{key}"),
                        ev.to_string(),
                        av.to_string(),
                    );
                }
                (Some(&ev), None) => {
                    record(
                        exp.tick,
                        format!("counters.{key}"),
                        ev.to_string(),
                        "<missing>".to_string(),
                    );
                }
                (None, Some(&av)) => {
                    record(
                        exp.tick,
                        format!("counters.{key}"),
                        "<missing>".to_string(),
                        av.to_string(),
                    );
                }
                (None, None) => {}
            }
        }

        // 6. Exact tag set comparison.
        for tag in exp.tags.symmetric_difference(&act.tags) {
            let in_exp = exp.tags.contains(tag);
            record(
                exp.tick,
                format!("tags.{tag}"),
                if in_exp { "present" } else { "absent" }.to_string(),
                if in_exp { "absent" } else { "present" }.to_string(),
            );
        }

        // 7. Exact ordered event comparison.
        let min_ev = exp.events.len().min(act.events.len());
        for ev_idx in 0..min_ev {
            if exp.events[ev_idx] != act.events[ev_idx] {
                record(
                    exp.tick,
                    format!("events[{ev_idx}]"),
                    exp.events[ev_idx].clone(),
                    act.events[ev_idx].clone(),
                );
            }
        }
        if exp.events.len() != act.events.len() {
            record(
                exp.tick,
                "events.len".to_string(),
                exp.events.len().to_string(),
                act.events.len().to_string(),
            );
        }
    }

    if expected.frames.len() != actual.frames.len() {
        let div_tick = expected
            .frames
            .get(common_len)
            .or_else(|| actual.frames.get(common_len))
            .map_or(common_len as u64, |f| f.tick);
        record(
            div_tick,
            "frames.len".to_string(),
            expected.frames.len().to_string(),
            actual.frames.len().to_string(),
        );
    }

    (count, first)
}

fn compare_matched_pair(
    rel_path: &str,
    expected: &OracleTrace,
    actual: &OracleTrace,
    tol: BatchDiffTolerance,
) -> TraceComparisonEntry {
    let expected_digest = Some(expected.trace_digest());
    let actual_digest = Some(actual.trace_digest());
    let sheet_id = expected.sheet_id.clone();

    // Always invoke the canonical `foreplay_ir::oracle_trace::diff_traces` oracle.
    let oracle_report = diff_traces(expected, actual, tol.to_oracle_tolerance());

    let (passed, divergence_count, first_divergence) = if tol.validate().is_err() {
        let (count, first) = collect_trace_divergences(expected, actual, tol);
        (false, count.max(1), first)
    } else if tol.rel_tol == 0.0 {
        if oracle_report.passed {
            (true, 0, None)
        } else {
            let (count, fallback_first) = collect_trace_divergences(expected, actual, tol);
            let first = oracle_report
                .first_divergence
                .as_ref()
                .map(format_oracle_divergence)
                .or(fallback_first);
            (false, count.max(1), first)
        }
    } else if oracle_report.passed {
        (true, 0, None)
    } else {
        let (count, first) = collect_trace_divergences(expected, actual, tol);
        (count == 0, count, first)
    };

    TraceComparisonEntry {
        sheet_id,
        relative_path: rel_path.to_string(),
        status: if passed {
            TraceComparisonStatus::Passed
        } else {
            TraceComparisonStatus::Diverged
        },
        expected_digest,
        actual_digest,
        divergence_count,
        first_divergence,
        error: None,
    }
}

/// Deterministically compares in-memory maps of expected (UE 5.8) and actual (Rust)
/// [`OracleTrace`] results keyed by normalized forward-slash relative path.
///
/// Accepts [`BatchDiffTolerance`], `&BatchDiffTolerance`, [`OracleTolerance`], or
/// `&OracleTolerance`.
#[must_use]
pub fn compare_trace_maps(
    expected: &BTreeMap<String, Result<OracleTrace, String>>,
    actual: &BTreeMap<String, Result<OracleTrace, String>>,
    tolerance: impl Into<BatchDiffTolerance>,
) -> HyperBatchOracleReport {
    let tol = tolerance.into();
    let all_keys: BTreeSet<&str> = expected
        .keys()
        .chain(actual.keys())
        .map(String::as_str)
        .collect();

    let mut passed = 0_usize;
    let mut diverged = 0_usize;
    let mut missing_actual = 0_usize;
    let mut extra_actual = 0_usize;
    let mut parse_errors = 0_usize;
    let mut parity_candidate_set = BTreeSet::new();
    let mut entries = Vec::with_capacity(all_keys.len());

    for rel_path in all_keys {
        let entry = match (expected.get(rel_path), actual.get(rel_path)) {
            (Some(Ok(exp)), Some(Ok(act))) => {
                let entry = compare_matched_pair(rel_path, exp, act, tol);
                match entry.status {
                    TraceComparisonStatus::Passed => {
                        passed += 1;
                        parity_candidate_set.insert(entry.sheet_id.clone());
                    }
                    TraceComparisonStatus::Diverged => {
                        diverged += 1;
                    }
                    _ => {}
                }
                entry
            }
            (Some(Ok(exp)), None) => {
                missing_actual += 1;
                TraceComparisonEntry {
                    sheet_id: exp.sheet_id.clone(),
                    relative_path: rel_path.to_string(),
                    status: TraceComparisonStatus::MissingActual,
                    expected_digest: Some(exp.trace_digest()),
                    actual_digest: None,
                    divergence_count: 0,
                    first_divergence: None,
                    error: None,
                }
            }
            (None, Some(Ok(act))) => {
                extra_actual += 1;
                TraceComparisonEntry {
                    sheet_id: act.sheet_id.clone(),
                    relative_path: rel_path.to_string(),
                    status: TraceComparisonStatus::ExtraActual,
                    expected_digest: None,
                    actual_digest: Some(act.trace_digest()),
                    divergence_count: 0,
                    first_divergence: None,
                    error: None,
                }
            }
            (Some(Ok(exp)), Some(Err(err))) => {
                parse_errors += 1;
                TraceComparisonEntry {
                    sheet_id: exp.sheet_id.clone(),
                    relative_path: rel_path.to_string(),
                    status: TraceComparisonStatus::ParseError,
                    expected_digest: Some(exp.trace_digest()),
                    actual_digest: None,
                    divergence_count: 0,
                    first_divergence: None,
                    error: Some(format!("actual parse error: {err}")),
                }
            }
            (Some(Err(err)), Some(Ok(act))) => {
                parse_errors += 1;
                TraceComparisonEntry {
                    sheet_id: act.sheet_id.clone(),
                    relative_path: rel_path.to_string(),
                    status: TraceComparisonStatus::ParseError,
                    expected_digest: None,
                    actual_digest: Some(act.trace_digest()),
                    divergence_count: 0,
                    first_divergence: None,
                    error: Some(format!("expected parse error: {err}")),
                }
            }
            (Some(Err(exp_err)), Some(Err(act_err))) => {
                parse_errors += 1;
                TraceComparisonEntry {
                    sheet_id: infer_sheet_id_from_path(rel_path),
                    relative_path: rel_path.to_string(),
                    status: TraceComparisonStatus::ParseError,
                    expected_digest: None,
                    actual_digest: None,
                    divergence_count: 0,
                    first_divergence: None,
                    error: Some(format!(
                        "expected parse error: {exp_err}; actual parse error: {act_err}"
                    )),
                }
            }
            (Some(Err(exp_err)), None) => {
                parse_errors += 1;
                TraceComparisonEntry {
                    sheet_id: infer_sheet_id_from_path(rel_path),
                    relative_path: rel_path.to_string(),
                    status: TraceComparisonStatus::ParseError,
                    expected_digest: None,
                    actual_digest: None,
                    divergence_count: 0,
                    first_divergence: None,
                    error: Some(format!("expected parse error: {exp_err}")),
                }
            }
            (None, Some(Err(act_err))) => {
                parse_errors += 1;
                TraceComparisonEntry {
                    sheet_id: infer_sheet_id_from_path(rel_path),
                    relative_path: rel_path.to_string(),
                    status: TraceComparisonStatus::ParseError,
                    expected_digest: None,
                    actual_digest: None,
                    divergence_count: 0,
                    first_divergence: None,
                    error: Some(format!("actual parse error: {act_err}")),
                }
            }
            (None, None) => continue,
        };
        entries.push(entry);
    }

    let mut report = HyperBatchOracleReport {
        schema_version: HYPER_BATCH_ORACLE_SCHEMA_VERSION,
        expected_count: expected.len(),
        actual_count: actual.len(),
        passed,
        diverged,
        missing_actual,
        extra_actual,
        parse_errors,
        parity_candidates: parity_candidate_set.into_iter().collect(),
        entries,
        report_digest: 0,
    };
    report.report_digest = report.compute_report_digest();
    report
}

fn normalize_relative_path(root: &Path, path: &Path) -> Option<String> {
    let rel = path.strip_prefix(root).ok()?;
    let mut parts = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(seg) => parts.push(seg.to_string_lossy().into_owned()),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("/"))
    }
}

fn collect_json_files_recursive(
    root: &Path,
    canonical_root: &Path,
    dir: &Path,
    visited_dirs: &mut BTreeSet<PathBuf>,
    out: &mut BTreeMap<String, PathBuf>,
) -> Result<(), BatchOracleError> {
    let read_dir = fs::read_dir(dir).map_err(|source| BatchOracleError::Io {
        path: dir.to_path_buf(),
        source,
    })?;

    let mut child_paths: Vec<PathBuf> = Vec::new();
    for entry_res in read_dir {
        let entry = entry_res.map_err(|source| BatchOracleError::Io {
            path: dir.to_path_buf(),
            source,
        })?;
        child_paths.push(entry.path());
    }
    child_paths.sort();

    for path in child_paths {
        let meta = match fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(_) => continue,
        };

        let file_type = meta.file_type();
        if file_type.is_symlink() {
            // Safely ignore broken symlinks or symlinks resolving outside `root`.
            let Ok(resolved) = fs::canonicalize(&path) else {
                continue;
            };
            if !resolved.starts_with(canonical_root) {
                continue;
            }
            let Ok(target_meta) = fs::metadata(&resolved) else {
                continue;
            };
            if target_meta.is_dir() {
                if visited_dirs.insert(resolved) {
                    collect_json_files_recursive(root, canonical_root, &path, visited_dirs, out)?;
                }
            } else if target_meta.is_file()
                && path.extension().and_then(|e| e.to_str()) == Some("json")
                && let Some(rel) = normalize_relative_path(root, &path)
            {
                out.insert(rel, path);
            }
        } else if file_type.is_dir() {
            if let Ok(resolved) = fs::canonicalize(&path)
                && visited_dirs.insert(resolved)
            {
                collect_json_files_recursive(root, canonical_root, &path, visited_dirs, out)?;
            }
        } else if file_type.is_file()
            && path.extension().and_then(|e| e.to_str()) == Some("json")
            && let Some(rel) = normalize_relative_path(root, &path)
        {
            out.insert(rel, path);
        }
    }
    Ok(())
}

/// Recursively reads and parses all `.json` [`OracleTrace`] files under `dir` into a
/// sorted map keyed by normalized forward-slash relative path.
///
/// Strictly read-only; symlinks resolving outside `dir` and non-`.json` files are ignored.
pub fn load_trace_directory(
    dir: &Path,
) -> Result<BTreeMap<String, Result<OracleTrace, String>>, BatchOracleError> {
    let meta = fs::metadata(dir).map_err(|source| BatchOracleError::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    if !meta.is_dir() {
        return Err(BatchOracleError::NotADirectory {
            path: dir.to_path_buf(),
        });
    }

    let canonical_root = fs::canonicalize(dir).map_err(|source| BatchOracleError::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    let mut visited_dirs = BTreeSet::new();
    visited_dirs.insert(canonical_root.clone());

    let mut files = BTreeMap::new();
    collect_json_files_recursive(dir, &canonical_root, dir, &mut visited_dirs, &mut files)?;

    let mut traces = BTreeMap::new();
    for (rel_path, full_path) in files {
        let parsed = match fs::read_to_string(&full_path) {
            Ok(contents) => OracleTrace::from_json(&contents),
            Err(err) => Err(format!("failed to read UTF-8 trace file: {err}")),
        };
        traces.insert(rel_path, parsed);
    }
    Ok(traces)
}

/// Recursively compares all `.json` [`OracleTrace`] files under `expected_dir` (UE 5.8
/// reference recordings) and `actual_dir` (Rust outputs).
///
/// Strictly read-only: never modifies `expected_dir`, `actual_dir`, or any external ledger.
/// Malformed `.json` files are reported per-entry as [`TraceComparisonStatus::ParseError`]
/// without aborting the batch. Symlinks resolving outside each root directory and non-`.json`
/// files are cleanly ignored.
pub fn compare_trace_directories(
    expected_dir: &Path,
    actual_dir: &Path,
    tolerance: impl Into<BatchDiffTolerance>,
) -> Result<HyperBatchOracleReport, BatchOracleError> {
    let tol = tolerance.into();
    tol.validate()?;

    let expected = load_trace_directory(expected_dir)?;
    let actual = load_trace_directory(actual_dir)?;
    Ok(compare_trace_maps(&expected, &actual, tol))
}

#[derive(Debug, Deserialize)]
struct ParityLedgerView {
    #[serde(default)]
    rows: Vec<ParityRowView>,
}

#[derive(Debug, Deserialize)]
struct ParityRowView {
    name: String,
    #[serde(default)]
    sheet_id: Option<String>,
}

fn normalize_sheet_key(raw: &str) -> String {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    let stripped = if let Some(rest) = lower.strip_prefix("sheet_") {
        let after_digits = rest.trim_start_matches(|c: char| c.is_ascii_digit());
        after_digits.strip_prefix('_').unwrap_or(rest)
    } else {
        lower.as_str()
    };
    stripped
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect()
}

/// Cross-references `parity.json` (strictly read-only) against a [`HyperBatchOracleReport`],
/// reporting which rows already have matching `Passed` traces vs still waiting for recordings.
pub fn summarize_parity_coverage_readonly(
    parity_json_path: &Path,
    report: &HyperBatchOracleReport,
) -> Result<ParityCoverageSummary, BatchOracleError> {
    let raw = fs::read_to_string(parity_json_path).map_err(|source| BatchOracleError::Io {
        path: parity_json_path.to_path_buf(),
        source,
    })?;
    let ledger: ParityLedgerView =
        serde_json::from_str(&raw).map_err(|err| BatchOracleError::Json {
            path: parity_json_path.to_path_buf(),
            message: err.to_string(),
        })?;

    let mut exact_candidates: BTreeSet<String> = BTreeSet::new();
    let mut normalized_to_candidates: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut registry_row_name_to_candidates: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for candidate in &report.parity_candidates {
        exact_candidates.insert(candidate.clone());
        let norm = normalize_sheet_key(candidate);
        normalized_to_candidates
            .entry(norm)
            .or_default()
            .push(candidate.clone());
        for row_id in crate::hyper_93_registry::resolve_sheet_to_row_ids(candidate) {
            if let Some(spec) = crate::hyper_93_registry::lookup_row_spec(row_id) {
                registry_row_name_to_candidates
                    .entry(spec.name.to_ascii_lowercase())
                    .or_default()
                    .push(candidate.clone());
            }
        }
    }

    let mut matched_rows = Vec::new();
    let mut waiting_rows = Vec::new();
    let mut consumed_candidates: BTreeSet<String> = BTreeSet::new();

    for row in &ledger.rows {
        let mut matched = false;
        if let Some(ref sid) = row.sheet_id
            && exact_candidates.contains(sid)
        {
            matched = true;
            consumed_candidates.insert(sid.clone());
        }
        if !matched && exact_candidates.contains(&row.name) {
            matched = true;
            consumed_candidates.insert(row.name.clone());
        }
        if !matched {
            let norm = normalize_sheet_key(&row.name);
            if let Some(cands) = normalized_to_candidates.get(&norm) {
                matched = true;
                for c in cands {
                    consumed_candidates.insert(c.clone());
                }
            }
        }
        if !matched {
            let lower_name = row.name.to_ascii_lowercase();
            if let Some(cands) = registry_row_name_to_candidates.get(&lower_name) {
                matched = true;
                for c in cands {
                    consumed_candidates.insert(c.clone());
                }
            }
        }

        if matched {
            matched_rows.push(row.name.clone());
        } else {
            waiting_rows.push(row.name.clone());
        }
    }

    matched_rows.sort();
    waiting_rows.sort();

    let unmatched_passed_candidates: Vec<String> = report
        .parity_candidates
        .iter()
        .filter(|c| !consumed_candidates.contains(*c))
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    Ok(ParityCoverageSummary {
        total_rows: ledger.rows.len(),
        matched_passed: matched_rows.len(),
        waiting_for_recordings: waiting_rows.len(),
        matched_rows,
        waiting_rows,
        unmatched_passed_candidates,
    })
}

fn is_parity_json_filename(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| name.eq_ignore_ascii_case("parity.json"))
}

fn best_effort_canonical_path(path: &Path) -> PathBuf {
    if let Ok(c) = fs::canonicalize(path) {
        return c;
    }
    if let (Some(parent), Some(file_name)) = (path.parent(), path.file_name()) {
        let parent_dir = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        if let Ok(canon_parent) = fs::canonicalize(parent_dir) {
            return canon_parent.join(file_name);
        }
    }
    path.to_path_buf()
}

/// Validates that a `--json-out` report destination does not target `parity.json` (either
/// directly, via symlink, or matching `parity_json_path`).
pub fn validate_report_output_path(
    out_path: &Path,
    parity_json_path: Option<&Path>,
) -> Result<(), BatchOracleError> {
    if is_parity_json_filename(out_path) {
        return Err(BatchOracleError::ForbiddenOutputPath {
            path: out_path.to_path_buf(),
        });
    }

    if let Ok(link_target) = fs::read_link(out_path) {
        if is_parity_json_filename(&link_target) {
            return Err(BatchOracleError::ForbiddenOutputPath {
                path: out_path.to_path_buf(),
            });
        }
        let target_abs = if link_target.is_absolute() {
            link_target
        } else {
            out_path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join(link_target)
        };
        let resolved_target = best_effort_canonical_path(&target_abs);
        if is_parity_json_filename(&resolved_target) {
            return Err(BatchOracleError::ForbiddenOutputPath {
                path: out_path.to_path_buf(),
            });
        }
        if let Some(parity_path) = parity_json_path {
            if resolved_target == best_effort_canonical_path(parity_path) {
                return Err(BatchOracleError::ForbiddenOutputPath {
                    path: out_path.to_path_buf(),
                });
            }
        }
    }

    let resolved_out = best_effort_canonical_path(out_path);
    if is_parity_json_filename(&resolved_out) {
        return Err(BatchOracleError::ForbiddenOutputPath {
            path: out_path.to_path_buf(),
        });
    }

    if let Some(parity_path) = parity_json_path {
        let resolved_parity = best_effort_canonical_path(parity_path);
        if resolved_out == resolved_parity {
            return Err(BatchOracleError::ForbiddenOutputPath {
                path: out_path.to_path_buf(),
            });
        }
    }

    Ok(())
}
