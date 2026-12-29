// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]
//! Closed-Loop Oracle Divergence Classifier, Auto-Repair Synthesizer & Parameter-Space
//! Auto-Tuner (`foreplay-porthost::hyper_oracle_repair`).
//!
//! Implements the closed-loop compare-diagnose-synthesize-verify machine for Hyper UE 5.8
//! vs Foreplay Rust [`OracleTrace`] parity:
//! 1. **Structured Series Extraction** ([`extract_divergence_series`]) — captures every
//!    divergent scalar, counter, tag, event, missing/extra key, and digest-only frame
//!    without stopping at the first mismatch.
//! 2. **Deterministic Multi-Hypothesis Classifier** ([`diagnose_trace_divergence`]) —
//!    classifies divergences in strict priority order (`TickShift`, `ScaleMismatch`,
//!    `OffsetBias`, `AffineMismatch`, `ClampSaturation`, `EventReorder`, `MissingKey`,
//!    `ExtraKey`, `CounterDelta`, `TagMismatch`, `DigestOnly`, `Unclassified`).
//! 3. **Repair Synthesizer & Closed-Loop Verifier** ([`synthesize_repair_plan`],
//!    [`apply_trace_repair`], [`verify_closed_loop_repair`],
//!    [`synthesize_and_verify_repair`]) — synthesizes a minimal ordered [`RepairPatch`],
//!    applies it purely to `actual`, and re-runs `foreplay_ir::oracle_trace::diff_traces`
//!    to emit a cryptographically digested [`RepairVerificationReceipt`].
//! 4. **Parameter-Space Auto-Tuner** ([`RepairableTraceHarness`],
//!    [`auto_repair_harness_params`]) — deterministic damped Gauss-Newton
//!    (Levenberg-Marquardt) with central finite-difference Jacobians and coordinate
//!    refinement to recover live UE 5.8 simulation parameters directly from trace residuals.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f64::consts::PI;

use foreplay_ir::oracle_trace::{OracleFrame, OracleTrace, diff_traces};
use serde::{Deserialize, Serialize};

use crate::hyper_batch_oracle::BatchDiffTolerance;

/// Canonical schema version for repair patch and receipt payloads.
pub const HYPER_ORACLE_REPAIR_SCHEMA_VERSION: u32 = 1;

const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;
const TICK_SHIFT_MAX_LAG: i64 = 8;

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
fn fnv1a_i64(hash: u64, value: i64) -> u64 {
    fnv1a_bytes(hash, &value.to_le_bytes())
}

#[inline]
fn fnv1a_str(hash: u64, s: &str) -> u64 {
    let hash = fnv1a_u64(hash, s.len() as u64);
    fnv1a_bytes(hash, s.as_bytes())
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

/// Computes a deterministic 64-bit FNV-1a canonical content digest for an [`OracleFrame`]
/// from its `tick`, `scalars`, `counters`, `tags`, and `events` (ignoring `state_digest`).
#[must_use]
pub fn compute_canonical_frame_digest(frame: &OracleFrame) -> u64 {
    let mut h = FNV1A_OFFSET_BASIS;
    h = fnv1a_u64(h, frame.tick);

    h = fnv1a_u64(h, frame.scalars.len() as u64);
    for (k, &v) in &frame.scalars {
        h = fnv1a_str(h, k);
        h = fnv1a_u64(h, canonical_f64_bits(v));
    }

    h = fnv1a_u64(h, frame.counters.len() as u64);
    for (k, &v) in &frame.counters {
        h = fnv1a_str(h, k);
        h = fnv1a_i64(h, v);
    }

    h = fnv1a_u64(h, frame.tags.len() as u64);
    for tag in &frame.tags {
        h = fnv1a_str(h, tag);
    }

    h = fnv1a_u64(h, frame.events.len() as u64);
    for ev in &frame.events {
        h = fnv1a_str(h, ev);
    }
    h
}

/// Channel category inside an [`OracleFrame`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelKind {
    Scalar,
    Counter,
    Tag,
    Event,
    StateDigest,
    Metadata,
}

/// One aligned `(tick, expected, actual)` scalar observation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScalarSample {
    pub tick: u64,
    pub expected: f64,
    pub actual: f64,
}

/// One aligned `(tick, expected, actual)` integer counter observation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CounterSample {
    pub tick: u64,
    pub expected: i64,
    pub actual: i64,
}

/// Per-frame tag difference (`added` = present in actual only; `removed` = present in expected only).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TagFrameDiff {
    pub tick: u64,
    pub added: BTreeSet<String>,
    pub removed: BTreeSet<String>,
}

/// Per-frame event list difference, including whether the sorted multisets are identical.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventFrameDiff {
    pub tick: u64,
    pub expected: Vec<String>,
    pub actual: Vec<String>,
    pub same_multiset: bool,
}

/// Record of a scalar or counter key missing from or extra in the actual trace.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyAbsenceEntry {
    pub channel: ChannelKind,
    pub key: String,
    pub ticks: Vec<u64>,
}

/// Complete structured extraction of every divergence between an expected UE 5.8 trace
/// and an actual Rust trace under a [`BatchDiffTolerance`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DivergenceSeries {
    pub sheet_id: String,
    pub metadata_mismatches: Vec<String>,
    pub tick_mismatches: Vec<(usize, u64, u64)>,
    /// Divergent scalar samples per scalar key (only frames exceeding tolerance).
    pub scalar_divergences: BTreeMap<String, Vec<ScalarSample>>,
    /// Full finite aligned scalar series across common frames for each divergent scalar key
    /// (retains matching interior points required for `ClampSaturation` and OLS fitting).
    pub scalar_full_series: BTreeMap<String, Vec<ScalarSample>>,
    /// Divergent counter samples per counter key.
    pub counter_divergences: BTreeMap<String, Vec<CounterSample>>,
    /// Full aligned counter series across common frames for each divergent counter key.
    pub counter_full_series: BTreeMap<String, Vec<CounterSample>>,
    pub tag_diffs: Vec<TagFrameDiff>,
    pub event_diffs: Vec<EventFrameDiff>,
    pub missing_keys: Vec<KeyAbsenceEntry>,
    pub extra_keys: Vec<KeyAbsenceEntry>,
    /// Expected scalar values on ticks where the key was absent in `actual`.
    pub missing_scalar_expected: BTreeMap<String, Vec<(u64, f64)>>,
    /// Expected counter values on ticks where the key was absent in `actual`.
    pub missing_counter_expected: BTreeMap<String, Vec<(u64, i64)>>,
    /// Ticks where all payload channels matched and only `state_digest` differed.
    pub digest_only_frames: Vec<u64>,
    pub non_finite_fields: Vec<(u64, String)>,
    pub total_divergences: usize,
    pub max_scalar_delta: f64,
}

#[inline]
fn scalars_match(ev: f64, av: f64, tol: BatchDiffTolerance) -> bool {
    if !ev.is_finite() || !av.is_finite() {
        return false;
    }
    let ev_c = canonical_f64(ev);
    let av_c = canonical_f64(av);
    if tol.is_strict() {
        ev_c.to_bits() == av_c.to_bits()
    } else {
        let delta = (ev_c - av_c).abs();
        let scale = ev_c.abs().max(av_c.abs());
        delta <= tol.abs_tol + tol.rel_tol * scale
    }
}

/// Extracts every scalar, counter, tag, event, missing/extra key, metadata, tick, and
/// digest-only divergence between `expected` and `actual` without stopping at the first error.
#[must_use]
pub fn extract_divergence_series(
    expected: &OracleTrace,
    actual: &OracleTrace,
    tolerance: impl Into<BatchDiffTolerance>,
) -> DivergenceSeries {
    let tol = tolerance.into();
    let strict = tol.is_strict();

    let mut metadata_mismatches = Vec::new();
    let mut tick_mismatches = Vec::new();
    let mut scalar_divergences: BTreeMap<String, Vec<ScalarSample>> = BTreeMap::new();
    let mut all_scalar_series: BTreeMap<String, Vec<ScalarSample>> = BTreeMap::new();
    let mut counter_divergences: BTreeMap<String, Vec<CounterSample>> = BTreeMap::new();
    let mut all_counter_series: BTreeMap<String, Vec<CounterSample>> = BTreeMap::new();
    let mut tag_diffs = Vec::new();
    let mut event_diffs = Vec::new();
    let mut missing_map: BTreeMap<(ChannelKind, String), Vec<u64>> = BTreeMap::new();
    let mut extra_map: BTreeMap<(ChannelKind, String), Vec<u64>> = BTreeMap::new();
    let mut missing_scalar_expected: BTreeMap<String, Vec<(u64, f64)>> = BTreeMap::new();
    let mut missing_counter_expected: BTreeMap<String, Vec<(u64, i64)>> = BTreeMap::new();
    let mut digest_only_frames = Vec::new();
    let mut non_finite_fields = Vec::new();

    let mut total_divergences = 0_usize;
    let mut max_scalar_delta = 0.0_f64;

    if let Err(err) = tol.validate() {
        metadata_mismatches.push(format!("tolerance: {err}"));
        total_divergences += 1;
    }

    if expected.schema_version != actual.schema_version {
        metadata_mismatches.push(format!(
            "schema_version: expected={} actual={}",
            expected.schema_version, actual.schema_version
        ));
        total_divergences += 1;
    }
    if expected.sheet_id != actual.sheet_id {
        metadata_mismatches.push(format!(
            "sheet_id: expected={} actual={}",
            expected.sheet_id, actual.sheet_id
        ));
        total_divergences += 1;
    }
    if expected.hz != actual.hz {
        metadata_mismatches.push(format!("hz: expected={} actual={}", expected.hz, actual.hz));
        total_divergences += 1;
    }

    let common_len = expected.frames.len().min(actual.frames.len());
    for idx in 0..common_len {
        let exp = &expected.frames[idx];
        let act = &actual.frames[idx];
        let mut frame_payload_diverged = false;

        // 1. Non-finite checks.
        for (k, &v) in &exp.scalars {
            if !v.is_finite() {
                non_finite_fields.push((exp.tick, format!("expected.scalars.{k}")));
                total_divergences += 1;
                frame_payload_diverged = true;
            }
        }
        for (k, &v) in &act.scalars {
            if !v.is_finite() {
                non_finite_fields.push((exp.tick, format!("actual.scalars.{k}")));
                total_divergences += 1;
                frame_payload_diverged = true;
            }
        }

        // 2. Tick alignment.
        if exp.tick.abs_diff(act.tick) > tol.tick_window {
            tick_mismatches.push((idx, exp.tick, act.tick));
            total_divergences += 1;
            frame_payload_diverged = true;
        }

        // 3. Scalars.
        let scalar_keys: BTreeSet<&str> = exp
            .scalars
            .keys()
            .chain(act.scalars.keys())
            .map(String::as_str)
            .collect();
        for key in scalar_keys {
            match (exp.scalars.get(key), act.scalars.get(key)) {
                (Some(&ev), Some(&av)) if ev.is_finite() && av.is_finite() => {
                    let ev_c = canonical_f64(ev);
                    let av_c = canonical_f64(av);
                    let sample = ScalarSample {
                        tick: exp.tick,
                        expected: ev_c,
                        actual: av_c,
                    };
                    all_scalar_series
                        .entry(key.to_string())
                        .or_default()
                        .push(sample);

                    let delta = (ev_c - av_c).abs();
                    if delta > max_scalar_delta {
                        max_scalar_delta = delta;
                    }
                    if !scalars_match(ev_c, av_c, tol) {
                        scalar_divergences
                            .entry(key.to_string())
                            .or_default()
                            .push(sample);
                        total_divergences += 1;
                        frame_payload_diverged = true;
                    }
                }
                (Some(&ev), None) => {
                    missing_map
                        .entry((ChannelKind::Scalar, key.to_string()))
                        .or_default()
                        .push(exp.tick);
                    if ev.is_finite() {
                        missing_scalar_expected
                            .entry(key.to_string())
                            .or_default()
                            .push((exp.tick, canonical_f64(ev)));
                    }
                    total_divergences += 1;
                    frame_payload_diverged = true;
                }
                (None, Some(_)) => {
                    extra_map
                        .entry((ChannelKind::Scalar, key.to_string()))
                        .or_default()
                        .push(exp.tick);
                    total_divergences += 1;
                    frame_payload_diverged = true;
                }
                _ => {}
            }
        }

        // 4. Counters.
        let counter_keys: BTreeSet<&str> = exp
            .counters
            .keys()
            .chain(act.counters.keys())
            .map(String::as_str)
            .collect();
        for key in counter_keys {
            match (exp.counters.get(key), act.counters.get(key)) {
                (Some(&ev), Some(&av)) => {
                    let sample = CounterSample {
                        tick: exp.tick,
                        expected: ev,
                        actual: av,
                    };
                    all_counter_series
                        .entry(key.to_string())
                        .or_default()
                        .push(sample);
                    if ev != av {
                        counter_divergences
                            .entry(key.to_string())
                            .or_default()
                            .push(sample);
                        total_divergences += 1;
                        frame_payload_diverged = true;
                    }
                }
                (Some(&ev), None) => {
                    missing_map
                        .entry((ChannelKind::Counter, key.to_string()))
                        .or_default()
                        .push(exp.tick);
                    missing_counter_expected
                        .entry(key.to_string())
                        .or_default()
                        .push((exp.tick, ev));
                    total_divergences += 1;
                    frame_payload_diverged = true;
                }
                (None, Some(_)) => {
                    extra_map
                        .entry((ChannelKind::Counter, key.to_string()))
                        .or_default()
                        .push(exp.tick);
                    total_divergences += 1;
                    frame_payload_diverged = true;
                }
                (None, None) => {}
            }
        }

        // 5. Tags.
        if exp.tags != act.tags {
            let added: BTreeSet<String> = act.tags.difference(&exp.tags).cloned().collect();
            let removed: BTreeSet<String> = exp.tags.difference(&act.tags).cloned().collect();
            total_divergences += added.len() + removed.len();
            tag_diffs.push(TagFrameDiff {
                tick: exp.tick,
                added,
                removed,
            });
            frame_payload_diverged = true;
        }

        // 6. Events.
        if exp.events != act.events {
            let mut exp_sorted = exp.events.clone();
            let mut act_sorted = act.events.clone();
            exp_sorted.sort();
            act_sorted.sort();
            let same_multiset = exp_sorted == act_sorted;

            let min_ev = exp.events.len().min(act.events.len());
            for ev_idx in 0..min_ev {
                if exp.events[ev_idx] != act.events[ev_idx] {
                    total_divergences += 1;
                }
            }
            if exp.events.len() != act.events.len() {
                total_divergences += 1;
            }
            event_diffs.push(EventFrameDiff {
                tick: exp.tick,
                expected: exp.events.clone(),
                actual: act.events.clone(),
                same_multiset,
            });
            frame_payload_diverged = true;
        }

        // 7. State digest.
        if strict && exp.state_digest != act.state_digest {
            total_divergences += 1;
            if !frame_payload_diverged {
                digest_only_frames.push(exp.tick);
            }
        }
    }

    if expected.frames.len() != actual.frames.len() {
        metadata_mismatches.push(format!(
            "frames.len: expected={} actual={}",
            expected.frames.len(),
            actual.frames.len()
        ));
        total_divergences += 1;
    }

    let scalar_full_series: BTreeMap<String, Vec<ScalarSample>> = scalar_divergences
        .keys()
        .filter_map(|k| all_scalar_series.remove(k).map(|v| (k.clone(), v)))
        .collect();
    let counter_full_series: BTreeMap<String, Vec<CounterSample>> = counter_divergences
        .keys()
        .filter_map(|k| all_counter_series.remove(k).map(|v| (k.clone(), v)))
        .collect();

    let missing_keys: Vec<KeyAbsenceEntry> = missing_map
        .into_iter()
        .map(|((channel, key), ticks)| KeyAbsenceEntry {
            channel,
            key,
            ticks,
        })
        .collect();
    let extra_keys: Vec<KeyAbsenceEntry> = extra_map
        .into_iter()
        .map(|((channel, key), ticks)| KeyAbsenceEntry {
            channel,
            key,
            ticks,
        })
        .collect();

    DivergenceSeries {
        sheet_id: expected.sheet_id.clone(),
        metadata_mismatches,
        tick_mismatches,
        scalar_divergences,
        scalar_full_series,
        counter_divergences,
        counter_full_series,
        tag_diffs,
        event_diffs,
        missing_keys,
        extra_keys,
        missing_scalar_expected,
        missing_counter_expected,
        digest_only_frames,
        non_finite_fields,
        total_divergences,
        max_scalar_delta,
    }
}

/// Deterministic multi-hypothesis classification of an oracle trace divergence.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DivergenceClass {
    ScaleMismatch {
        factor: f64,
        max_residual: f64,
    },
    OffsetBias {
        offset: f64,
        max_residual: f64,
    },
    AffineMismatch {
        scale: f64,
        offset: f64,
        max_residual: f64,
    },
    ClampSaturation {
        min_bound: Option<f64>,
        max_bound: Option<f64>,
        max_residual: f64,
    },
    TickShift {
        lag_frames: i64,
        max_residual: f64,
    },
    EventReorder {
        divergent_ticks: usize,
    },
    MissingKey {
        key: String,
        channel: ChannelKind,
    },
    ExtraKey {
        key: String,
        channel: ChannelKind,
    },
    CounterDelta {
        key: String,
        constant_offset: Option<i64>,
    },
    TagMismatch {
        added: BTreeSet<String>,
        removed: BTreeSet<String>,
    },
    DigestOnly {
        divergent_frames: usize,
    },
    Unclassified {
        max_abs_delta: f64,
    },
}

impl DivergenceClass {
    fn priority_rank(&self) -> u8 {
        match self {
            Self::TickShift { .. } => 0,
            Self::ScaleMismatch { .. } => 1,
            Self::OffsetBias { .. } => 2,
            Self::AffineMismatch { .. } => 3,
            Self::ClampSaturation { .. } => 4,
            Self::EventReorder { .. } => 5,
            Self::MissingKey { .. } => 6,
            Self::ExtraKey { .. } => 7,
            Self::CounterDelta { .. } => 8,
            Self::TagMismatch { .. } => 9,
            Self::DigestOnly { .. } => 10,
            Self::Unclassified { .. } => 11,
        }
    }

    /// Stable short tag name for summaries and deterministic hashing.
    #[must_use]
    pub const fn kind_name(&self) -> &'static str {
        match self {
            Self::ScaleMismatch { .. } => "scale_mismatch",
            Self::OffsetBias { .. } => "offset_bias",
            Self::AffineMismatch { .. } => "affine_mismatch",
            Self::ClampSaturation { .. } => "clamp_saturation",
            Self::TickShift { .. } => "tick_shift",
            Self::EventReorder { .. } => "event_reorder",
            Self::MissingKey { .. } => "missing_key",
            Self::ExtraKey { .. } => "extra_key",
            Self::CounterDelta { .. } => "counter_delta",
            Self::TagMismatch { .. } => "tag_mismatch",
            Self::DigestOnly { .. } => "digest_only",
            Self::Unclassified { .. } => "unclassified",
        }
    }
}

/// Diagnosis of one divergent channel/key inside a [`TraceDiagnosis`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChannelDiagnosis {
    pub channel: ChannelKind,
    pub key: String,
    pub classification: DivergenceClass,
    pub divergent_samples: usize,
}

/// Complete trace-level divergence diagnosis across all channels.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraceDiagnosis {
    pub sheet_id: String,
    pub total_divergences: usize,
    pub max_scalar_delta: f64,
    pub primary_class: Option<DivergenceClass>,
    pub channel_diagnoses: Vec<ChannelDiagnosis>,
}

fn snap_clean_scale(raw: f64) -> f64 {
    if !raw.is_finite() {
        return raw;
    }
    let known_constants = [
        raw.round(),
        (raw * 100.0).round() / 100.0,
        (raw * 1000.0).round() / 1000.0,
        100.0,
        0.01,
        1000.0,
        0.001,
        1.2,
        1.0 / 1.2,
        180.0 / PI,
        PI / 180.0,
    ];
    let tol = 1e-11 * raw.abs().max(1.0);
    for cand in known_constants {
        if cand.is_finite() && (raw - cand).abs() <= tol {
            return canonical_f64(cand);
        }
    }
    canonical_f64(raw)
}

fn snap_clean_value(raw: f64) -> f64 {
    if !raw.is_finite() {
        return raw;
    }
    let tol = 1e-11 * raw.abs().max(1.0);
    for cand in [raw.round(), (raw * 1000.0).round() / 1000.0] {
        if (raw - cand).abs() <= tol {
            return canonical_f64(cand);
        }
    }
    canonical_f64(raw)
}

#[inline]
fn apply_clamp(v: f64, min_bound: Option<f64>, max_bound: Option<f64>) -> f64 {
    let mut out = v;
    if let Some(lo) = min_bound
        && out < lo
    {
        out = lo;
    }
    if let Some(hi) = max_bound
        && out > hi
    {
        out = hi;
    }
    canonical_f64(out)
}

fn fit_tolerance_for_samples(samples: &[ScalarSample], tol: BatchDiffTolerance) -> f64 {
    let scale_mag = samples
        .iter()
        .map(|s| s.expected.abs().max(s.actual.abs()))
        .fold(0.0_f64, f64::max)
        .max(1.0);
    (tol.abs_tol + tol.rel_tol * scale_mag).max(1e-6 * scale_mag)
}

fn classify_scalar_channel(samples: &[ScalarSample], tol: BatchDiffTolerance) -> DivergenceClass {
    if samples.is_empty() {
        return DivergenceClass::Unclassified { max_abs_delta: 0.0 };
    }

    let max_abs_delta = samples
        .iter()
        .map(|s| (s.expected - s.actual).abs())
        .fold(0.0_f64, f64::max);
    let fit_eps = fit_tolerance_for_samples(samples, tol);

    // Hypothesis A: ScaleMismatch (exp ≈ k * act).
    let scale_fit: Option<(f64, f64)> = {
        let mut sum_xx = 0.0_f64;
        let mut sum_xy = 0.0_f64;
        for s in samples {
            sum_xx += s.actual * s.actual;
            sum_xy += s.actual * s.expected;
        }
        if sum_xx.is_finite() && sum_xx > 1e-24 && sum_xy.is_finite() {
            let raw_k = sum_xy / sum_xx;
            if raw_k.is_finite() && (raw_k - 1.0).abs() > 1e-15 {
                let raw_res = samples
                    .iter()
                    .map(|s| (s.expected - raw_k * s.actual).abs())
                    .fold(0.0_f64, f64::max);
                let snapped_k = snap_clean_scale(raw_k);
                let snapped_res = samples
                    .iter()
                    .map(|s| (s.expected - snapped_k * s.actual).abs())
                    .fold(0.0_f64, f64::max);
                let (k, res) = if snapped_res <= raw_res.max(fit_eps * 1e-4) {
                    (snapped_k, snapped_res)
                } else {
                    (canonical_f64(raw_k), raw_res)
                };
                if res.is_finite() && res <= fit_eps {
                    Some((k, res))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        }
    };

    // Hypothesis B: OffsetBias (exp ≈ act + b).
    let offset_fit: Option<(f64, f64)> = {
        let sum_diff: f64 = samples.iter().map(|s| s.expected - s.actual).sum();
        let raw_b = sum_diff / (samples.len() as f64);
        if raw_b.is_finite() && raw_b.abs() > 1e-15 {
            let raw_res = samples
                .iter()
                .map(|s| (s.expected - (s.actual + raw_b)).abs())
                .fold(0.0_f64, f64::max);
            let snapped_b = snap_clean_value(raw_b);
            let snapped_res = samples
                .iter()
                .map(|s| (s.expected - (s.actual + snapped_b)).abs())
                .fold(0.0_f64, f64::max);
            let (b, res) = if snapped_res <= raw_res.max(fit_eps * 1e-4) {
                (snapped_b, snapped_res)
            } else {
                (canonical_f64(raw_b), raw_res)
            };
            if res.is_finite() && res <= fit_eps {
                Some((b, res))
            } else {
                None
            }
        } else {
            None
        }
    };

    // Strict priority: ScaleMismatch > OffsetBias, unless OffsetBias strictly beats
    // ScaleMismatch's residual (prevents narrow-range offset biases from misclassifying as scale).
    match (scale_fit, offset_fit) {
        (Some((_, s_res)), Some((offset, max_residual)))
            if max_residual + 1e-12 * fit_eps < s_res =>
        {
            return DivergenceClass::OffsetBias {
                offset,
                max_residual,
            };
        }
        (Some((factor, max_residual)), _) => {
            return DivergenceClass::ScaleMismatch {
                factor,
                max_residual,
            };
        }
        (None, Some((offset, max_residual))) => {
            return DivergenceClass::OffsetBias {
                offset,
                max_residual,
            };
        }
        (None, None) => {}
    }

    // Hypothesis C: AffineMismatch (exp ≈ k * act + b via deterministic OLS; requires >= 3 samples).
    if samples.len() >= 3 {
        let n = samples.len() as f64;
        let mean_x = samples.iter().map(|s| s.actual).sum::<f64>() / n;
        let mean_y = samples.iter().map(|s| s.expected).sum::<f64>() / n;
        let mut sxx = 0.0_f64;
        let mut sxy = 0.0_f64;
        for s in samples {
            let dx = s.actual - mean_x;
            let dy = s.expected - mean_y;
            sxx += dx * dx;
            sxy += dx * dy;
        }
        if sxx.is_finite() && sxx > 1e-24 && sxy.is_finite() {
            let raw_k = sxy / sxx;
            let raw_b = mean_y - raw_k * mean_x;
            if raw_k.is_finite() && raw_b.is_finite() {
                let raw_res = samples
                    .iter()
                    .map(|s| (s.expected - (raw_k * s.actual + raw_b)).abs())
                    .fold(0.0_f64, f64::max);
                let sk = snap_clean_scale(raw_k);
                let sb = snap_clean_value(raw_b);
                let snapped_res = samples
                    .iter()
                    .map(|s| (s.expected - (sk * s.actual + sb)).abs())
                    .fold(0.0_f64, f64::max);
                let (scale, offset, max_residual) = if snapped_res <= raw_res.max(fit_eps * 1e-4) {
                    (sk, sb, snapped_res)
                } else {
                    (canonical_f64(raw_k), canonical_f64(raw_b), raw_res)
                };
                if max_residual.is_finite() && max_residual <= fit_eps {
                    return DivergenceClass::AffineMismatch {
                        scale,
                        offset,
                        max_residual,
                    };
                }
            }
        }
    }

    // Hypothesis D: ClampSaturation (interior points match, out-of-range points plateau at [lo, hi]).
    let mut interior_count = 0_usize;
    let mut hi_sat_expected = Vec::new();
    let mut lo_sat_expected = Vec::new();
    for s in samples {
        let diff = s.actual - s.expected;
        if diff.abs() <= fit_eps {
            interior_count += 1;
        } else if diff > fit_eps {
            hi_sat_expected.push(s.expected);
        } else {
            lo_sat_expected.push(s.expected);
        }
    }

    if interior_count > 0 && (!hi_sat_expected.is_empty() || !lo_sat_expected.is_empty()) {
        let mut valid = true;
        let max_bound = if hi_sat_expected.is_empty() {
            None
        } else {
            let mean_hi = hi_sat_expected.iter().sum::<f64>() / (hi_sat_expected.len() as f64);
            let snapped_hi = snap_clean_value(mean_hi);
            let plateau_ok = hi_sat_expected
                .iter()
                .all(|&v| (v - snapped_hi).abs() <= fit_eps);
            let ceiling_ok = samples.iter().all(|s| s.expected <= snapped_hi + fit_eps);
            if plateau_ok && ceiling_ok {
                Some(snapped_hi)
            } else {
                valid = false;
                None
            }
        };

        let min_bound = if lo_sat_expected.is_empty() {
            None
        } else {
            let mean_lo = lo_sat_expected.iter().sum::<f64>() / (lo_sat_expected.len() as f64);
            let snapped_lo = snap_clean_value(mean_lo);
            let plateau_ok = lo_sat_expected
                .iter()
                .all(|&v| (v - snapped_lo).abs() <= fit_eps);
            let floor_ok = samples.iter().all(|s| s.expected >= snapped_lo - fit_eps);
            if plateau_ok && floor_ok {
                Some(snapped_lo)
            } else {
                valid = false;
                None
            }
        };

        if valid && min_bound.zip(max_bound).is_none_or(|(lo, hi)| lo <= hi) {
            let max_residual = samples
                .iter()
                .map(|s| (s.expected - apply_clamp(s.actual, min_bound, max_bound)).abs())
                .fold(0.0_f64, f64::max);
            if max_residual.is_finite() && max_residual <= fit_eps {
                return DivergenceClass::ClampSaturation {
                    min_bound,
                    max_bound,
                    max_residual,
                };
            }
        }
    }

    DivergenceClass::Unclassified { max_abs_delta }
}

struct LagEvaluation {
    lag_frames: i64,
    overlap_frames: usize,
    payload_mismatches: usize,
    max_scalar_residual: f64,
}

fn evaluate_frame_lag(
    expected: &OracleTrace,
    actual: &OracleTrace,
    lag_frames: i64,
    tol: BatchDiffTolerance,
) -> LagEvaluation {
    let exp_len = expected.frames.len() as i64;
    let act_len = actual.frames.len() as i64;
    let mut overlap_frames = 0_usize;
    let mut payload_mismatches = 0_usize;
    let mut max_scalar_residual = 0.0_f64;

    for e_i in 0..exp_len {
        let a_i = e_i + lag_frames;
        if a_i < 0 || a_i >= act_len {
            continue;
        }
        overlap_frames += 1;
        let exp = &expected.frames[e_i as usize];
        let act = &actual.frames[a_i as usize];

        let scalar_keys: BTreeSet<&str> = exp
            .scalars
            .keys()
            .chain(act.scalars.keys())
            .map(String::as_str)
            .collect();
        for key in scalar_keys {
            match (exp.scalars.get(key), act.scalars.get(key)) {
                (Some(&ev), Some(&av)) if ev.is_finite() && av.is_finite() => {
                    let ev_c = canonical_f64(ev);
                    let av_c = canonical_f64(av);
                    let delta = (ev_c - av_c).abs();
                    if delta > max_scalar_residual {
                        max_scalar_residual = delta;
                    }
                    let scale = ev_c.abs().max(av_c.abs()).max(1.0);
                    let bound = (tol.abs_tol + tol.rel_tol * scale).max(1e-6 * scale);
                    if delta > bound {
                        payload_mismatches += 1;
                    }
                }
                _ => {
                    payload_mismatches += 1;
                }
            }
        }

        if exp.counters != act.counters {
            payload_mismatches += 1;
        }
        if exp.tags != act.tags {
            payload_mismatches += 1;
        }
        if exp.events != act.events {
            payload_mismatches += 1;
        }
    }

    LagEvaluation {
        lag_frames,
        overlap_frames,
        payload_mismatches,
        max_scalar_residual,
    }
}

/// Checks for pure tick-number offset (`actual[i].tick - expected[i].tick == constant`)
/// where all frame payloads already match at index `i`.
fn detect_pure_tick_header_offset(
    expected: &OracleTrace,
    actual: &OracleTrace,
    series: &DivergenceSeries,
) -> Option<i64> {
    if expected.frames.is_empty() || expected.frames.len() != actual.frames.len() {
        return None;
    }
    if series.tick_mismatches.len() != expected.frames.len() {
        return None;
    }
    if !series.scalar_divergences.is_empty()
        || !series.counter_divergences.is_empty()
        || !series.tag_diffs.is_empty()
        || !series.event_diffs.is_empty()
        || !series.missing_keys.is_empty()
        || !series.extra_keys.is_empty()
        || !series.non_finite_fields.is_empty()
        || !series.metadata_mismatches.is_empty()
    {
        return None;
    }

    let first_delta_i128 = i128::from(actual.frames[0].tick) - i128::from(expected.frames[0].tick);
    if first_delta_i128 == 0
        || first_delta_i128 <= i128::from(i64::MIN)
        || first_delta_i128 > i128::from(i64::MAX)
    {
        return None;
    }
    for (exp, act) in expected.frames.iter().zip(actual.frames.iter()) {
        let delta_i128 = i128::from(act.tick) - i128::from(exp.tick);
        if delta_i128 != first_delta_i128 {
            return None;
        }
    }
    Some(first_delta_i128 as i64)
}

/// Searches `lag ∈ -8..=8` (`lag != 0`) for exact frame-index alignment.
fn detect_frame_lag_shift(
    expected: &OracleTrace,
    actual: &OracleTrace,
    series: &DivergenceSeries,
    tol: BatchDiffTolerance,
) -> Option<(i64, f64)> {
    if expected.frames.len() < 2 || actual.frames.len() < 2 {
        return None;
    }

    let zero_eval = evaluate_frame_lag(expected, actual, 0, tol);
    if zero_eval.payload_mismatches == 0 && expected.frames.len() == actual.frames.len() {
        return None;
    }

    let min_len = expected.frames.len().min(actual.frames.len());
    let min_required_overlap = if min_len >= 4 {
        (min_len / 2).max(2)
    } else {
        1
    };

    let mut best: Option<LagEvaluation> = None;
    for lag in -TICK_SHIFT_MAX_LAG..=TICK_SHIFT_MAX_LAG {
        if lag == 0 {
            continue;
        }
        let eval = evaluate_frame_lag(expected, actual, lag, tol);
        if eval.overlap_frames < min_required_overlap {
            continue;
        }
        if eval.payload_mismatches != 0 {
            continue;
        }
        let replace = match &best {
            None => true,
            Some(prev) => {
                eval.max_scalar_residual < prev.max_scalar_residual
                    || (eval.max_scalar_residual == prev.max_scalar_residual
                        && eval.lag_frames.abs() < prev.lag_frames.abs())
            }
        };
        if replace {
            best = Some(eval);
        }
    }

    let best = best?;

    // Guard against misclassifying a pure scalar OffsetBias/ScaleMismatch on a linear ramp:
    // require either a non-scalar mismatch fixed by the shift, length shift match, or at least
    // one scalar channel that fails single-channel Scale/Offset/Affine/Clamp classification.
    let fixes_structural = !series.counter_divergences.is_empty()
        || !series.tag_diffs.is_empty()
        || !series.event_diffs.is_empty()
        || (expected.frames.len() != actual.frames.len()
            && (actual.frames.len() as i64 - expected.frames.len() as i64) == best.lag_frames);
    let fixes_unexplained_scalar = series.scalar_full_series.values().any(|full| {
        matches!(
            classify_scalar_channel(full, tol),
            DivergenceClass::Unclassified { .. }
        )
    });

    if fixes_structural || fixes_unexplained_scalar {
        Some((best.lag_frames, best.max_scalar_residual))
    } else {
        None
    }
}

/// Deterministically diagnoses every divergent channel between `expected` and `actual`.
#[must_use]
pub fn diagnose_trace_divergence(
    expected: &OracleTrace,
    actual: &OracleTrace,
    tolerance: impl Into<BatchDiffTolerance>,
) -> TraceDiagnosis {
    let tol = tolerance.into();
    let series = extract_divergence_series(expected, actual, tol);
    if series.total_divergences == 0 {
        return TraceDiagnosis {
            sheet_id: expected.sheet_id.clone(),
            total_divergences: 0,
            max_scalar_delta: series.max_scalar_delta,
            primary_class: None,
            channel_diagnoses: Vec::new(),
        };
    }

    let mut channel_diagnoses = Vec::new();

    // 1. Trace-wide TickShift checks (pure tick header offset OR frame lag search in -8..=8).
    if let Some(lag_frames) = detect_pure_tick_header_offset(expected, actual, &series) {
        let cls = DivergenceClass::TickShift {
            lag_frames,
            max_residual: 0.0,
        };
        channel_diagnoses.push(ChannelDiagnosis {
            channel: ChannelKind::Metadata,
            key: "tick".to_string(),
            classification: cls.clone(),
            divergent_samples: series.tick_mismatches.len(),
        });
        return TraceDiagnosis {
            sheet_id: expected.sheet_id.clone(),
            total_divergences: series.total_divergences,
            max_scalar_delta: series.max_scalar_delta,
            primary_class: Some(cls),
            channel_diagnoses,
        };
    }

    if let Some((lag_frames, max_residual)) = detect_frame_lag_shift(expected, actual, &series, tol)
    {
        let cls = DivergenceClass::TickShift {
            lag_frames,
            max_residual,
        };
        channel_diagnoses.push(ChannelDiagnosis {
            channel: ChannelKind::Metadata,
            key: "frames".to_string(),
            classification: cls.clone(),
            divergent_samples: series.total_divergences,
        });
        return TraceDiagnosis {
            sheet_id: expected.sheet_id.clone(),
            total_divergences: series.total_divergences,
            max_scalar_delta: series.max_scalar_delta,
            primary_class: Some(cls),
            channel_diagnoses,
        };
    }

    // 2. Missing & extra keys.
    for missing in &series.missing_keys {
        channel_diagnoses.push(ChannelDiagnosis {
            channel: missing.channel,
            key: missing.key.clone(),
            classification: DivergenceClass::MissingKey {
                key: missing.key.clone(),
                channel: missing.channel,
            },
            divergent_samples: missing.ticks.len(),
        });
    }
    for extra in &series.extra_keys {
        channel_diagnoses.push(ChannelDiagnosis {
            channel: extra.channel,
            key: extra.key.clone(),
            classification: DivergenceClass::ExtraKey {
                key: extra.key.clone(),
                channel: extra.channel,
            },
            divergent_samples: extra.ticks.len(),
        });
    }

    // 3. Per-key scalar classification (ScaleMismatch > OffsetBias > AffineMismatch > ClampSaturation > Unclassified).
    for (key, div_samples) in &series.scalar_divergences {
        let full = series
            .scalar_full_series
            .get(key)
            .map(Vec::as_slice)
            .unwrap_or(div_samples.as_slice());
        let classification = classify_scalar_channel(full, tol);
        channel_diagnoses.push(ChannelDiagnosis {
            channel: ChannelKind::Scalar,
            key: key.clone(),
            classification,
            divergent_samples: div_samples.len(),
        });
    }

    // 4. Per-key counter classification.
    for (key, div_samples) in &series.counter_divergences {
        let full = series
            .counter_full_series
            .get(key)
            .map(Vec::as_slice)
            .unwrap_or(div_samples.as_slice());
        let constant_offset = if let Some(first) = full.first() {
            first.expected.checked_sub(first.actual).filter(|&delta| {
                full.iter()
                    .all(|s| s.expected.checked_sub(s.actual) == Some(delta))
            })
        } else {
            None
        };
        channel_diagnoses.push(ChannelDiagnosis {
            channel: ChannelKind::Counter,
            key: key.clone(),
            classification: DivergenceClass::CounterDelta {
                key: key.clone(),
                constant_offset,
            },
            divergent_samples: div_samples.len(),
        });
    }

    // 5. Event diffs.
    if !series.event_diffs.is_empty() {
        let all_reorder = series.event_diffs.iter().all(|d| d.same_multiset);
        let classification = if all_reorder {
            DivergenceClass::EventReorder {
                divergent_ticks: series.event_diffs.len(),
            }
        } else {
            DivergenceClass::Unclassified {
                max_abs_delta: series.event_diffs.len() as f64,
            }
        };
        channel_diagnoses.push(ChannelDiagnosis {
            channel: ChannelKind::Event,
            key: "events".to_string(),
            classification,
            divergent_samples: series.event_diffs.len(),
        });
    }

    // 6. Tag diffs.
    if !series.tag_diffs.is_empty() {
        let mut added = BTreeSet::new();
        let mut removed = BTreeSet::new();
        for diff in &series.tag_diffs {
            added.extend(diff.added.iter().cloned());
            removed.extend(diff.removed.iter().cloned());
        }
        channel_diagnoses.push(ChannelDiagnosis {
            channel: ChannelKind::Tag,
            key: "tags".to_string(),
            classification: DivergenceClass::TagMismatch { added, removed },
            divergent_samples: series.tag_diffs.len(),
        });
    }

    // 7. Digest-only frames.
    if !series.digest_only_frames.is_empty() {
        channel_diagnoses.push(ChannelDiagnosis {
            channel: ChannelKind::StateDigest,
            key: "state_digest".to_string(),
            classification: DivergenceClass::DigestOnly {
                divergent_frames: series.digest_only_frames.len(),
            },
            divergent_samples: series.digest_only_frames.len(),
        });
    }

    // 8. Non-finite or uncaptured metadata mismatches.
    if channel_diagnoses.is_empty() && series.total_divergences > 0 {
        channel_diagnoses.push(ChannelDiagnosis {
            channel: ChannelKind::Metadata,
            key: "trace".to_string(),
            classification: DivergenceClass::Unclassified {
                max_abs_delta: series.max_scalar_delta,
            },
            divergent_samples: series.total_divergences,
        });
    }

    let primary_class = channel_diagnoses
        .iter()
        .min_by_key(|d| d.classification.priority_rank())
        .map(|d| d.classification.clone());

    TraceDiagnosis {
        sheet_id: expected.sheet_id.clone(),
        total_divergences: series.total_divergences,
        max_scalar_delta: series.max_scalar_delta,
        primary_class,
        channel_diagnoses,
    }
}

/// Source-index permutation restoring one frame's `events` sequence to match the reference order.
///
/// Applying this permutation sets `new_events[dst] = old_events[indices[dst]]`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventFramePermutation {
    pub frame_index: usize,
    pub indices: Vec<usize>,
}

/// Atomic deterministic repair operation synthesized for an [`OracleTrace`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum RepairOp {
    ScaleScalar {
        key: String,
        factor: f64,
    },
    OffsetScalar {
        key: String,
        offset: f64,
    },
    AffineScalar {
        key: String,
        scale: f64,
        offset: f64,
    },
    ClampScalar {
        key: String,
        min_bound: Option<f64>,
        max_bound: Option<f64>,
    },
    ShiftTraceTicks {
        lag_frames: i64,
    },
    OffsetFrameTicks {
        delta_ticks: i64,
    },
    TruncateFrames {
        len: usize,
    },
    CanonicalSortEvents,
    ReorderEvents {
        frame_permutations: Vec<EventFramePermutation>,
    },
    RecomputeFrameDigests,
    OffsetCounter {
        key: String,
        delta: i64,
    },
    InsertDefaultScalar {
        key: String,
        value: f64,
    },
    InsertDefaultCounter {
        key: String,
        value: i64,
    },
    RemoveExtraKey {
        key: String,
        channel: ChannelKind,
    },
    PatchTags {
        add: BTreeSet<String>,
        remove: BTreeSet<String>,
    },
}

/// Ordered repair patch synthesized by [`synthesize_repair_plan`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RepairPatch {
    pub schema_version: u32,
    pub sheet_id: String,
    pub ops: Vec<RepairOp>,
}

/// Synthesizes the minimal ordered [`RepairPatch`] targeting every diagnosed divergence.
#[must_use]
pub fn synthesize_repair_plan(
    expected: &OracleTrace,
    actual: &OracleTrace,
    tolerance: impl Into<BatchDiffTolerance>,
) -> RepairPatch {
    let tol = tolerance.into();
    let series = extract_divergence_series(expected, actual, tol);
    let diagnosis = diagnose_trace_divergence(expected, actual, tol);
    let mut ops = Vec::new();

    if series.total_divergences == 0 {
        return RepairPatch {
            schema_version: HYPER_ORACLE_REPAIR_SCHEMA_VERSION,
            sheet_id: expected.sheet_id.clone(),
            ops,
        };
    }

    let expected_uses_canonical_digests = !expected.frames.is_empty()
        && expected
            .frames
            .iter()
            .all(|f| f.state_digest == compute_canonical_frame_digest(f));
    let any_digest_mismatch = expected.frames.len() != actual.frames.len()
        || expected
            .frames
            .iter()
            .zip(actual.frames.iter())
            .any(|(e, a)| e.state_digest != a.state_digest);

    // Handle trace-wide TickShift first.
    if let Some(DivergenceClass::TickShift { lag_frames, .. }) = &diagnosis.primary_class {
        if detect_pure_tick_header_offset(expected, actual, &series).is_some() {
            ops.push(RepairOp::OffsetFrameTicks {
                delta_ticks: -(*lag_frames),
            });
        } else {
            ops.push(RepairOp::ShiftTraceTicks {
                lag_frames: *lag_frames,
            });
            if actual.frames.len() > expected.frames.len() {
                ops.push(RepairOp::TruncateFrames {
                    len: expected.frames.len(),
                });
            }
        }
        if expected_uses_canonical_digests && any_digest_mismatch {
            ops.push(RepairOp::RecomputeFrameDigests);
        }
        return RepairPatch {
            schema_version: HYPER_ORACLE_REPAIR_SCHEMA_VERSION,
            sheet_id: expected.sheet_id.clone(),
            ops,
        };
    }

    let mut need_event_sort = false;
    let mut need_digest_recompute = false;

    for diag in &diagnosis.channel_diagnoses {
        match &diag.classification {
            DivergenceClass::ScaleMismatch { factor, .. } => {
                ops.push(RepairOp::ScaleScalar {
                    key: diag.key.clone(),
                    factor: *factor,
                });
            }
            DivergenceClass::OffsetBias { offset, .. } => {
                ops.push(RepairOp::OffsetScalar {
                    key: diag.key.clone(),
                    offset: *offset,
                });
            }
            DivergenceClass::AffineMismatch { scale, offset, .. } => {
                ops.push(RepairOp::AffineScalar {
                    key: diag.key.clone(),
                    scale: *scale,
                    offset: *offset,
                });
            }
            DivergenceClass::ClampSaturation {
                min_bound,
                max_bound,
                ..
            } => {
                ops.push(RepairOp::ClampScalar {
                    key: diag.key.clone(),
                    min_bound: *min_bound,
                    max_bound: *max_bound,
                });
            }
            DivergenceClass::MissingKey { key, channel } => match channel {
                ChannelKind::Scalar => {
                    if let Some(vals) = series.missing_scalar_expected.get(key)
                        && !vals.is_empty()
                    {
                        let mean = vals.iter().map(|&(_, v)| v).sum::<f64>() / (vals.len() as f64);
                        ops.push(RepairOp::InsertDefaultScalar {
                            key: key.clone(),
                            value: snap_clean_value(mean),
                        });
                    }
                }
                ChannelKind::Counter => {
                    if let Some(vals) = series.missing_counter_expected.get(key)
                        && let Some(&(_, first_v)) = vals.first()
                        && vals.iter().all(|&(_, v)| v == first_v)
                    {
                        ops.push(RepairOp::InsertDefaultCounter {
                            key: key.clone(),
                            value: first_v,
                        });
                    }
                }
                _ => {}
            },
            DivergenceClass::ExtraKey { key, channel } => {
                ops.push(RepairOp::RemoveExtraKey {
                    key: key.clone(),
                    channel: *channel,
                });
            }
            DivergenceClass::CounterDelta {
                key,
                constant_offset: Some(delta),
            } => {
                ops.push(RepairOp::OffsetCounter {
                    key: key.clone(),
                    delta: *delta,
                });
            }
            DivergenceClass::EventReorder { .. } => {
                need_event_sort = true;
            }
            DivergenceClass::TagMismatch { added, removed } => {
                // Only patch tags globally when safe across all expected frames.
                let safe_add: BTreeSet<String> = removed
                    .iter()
                    .filter(|t| expected.frames.iter().all(|f| f.tags.contains(*t)))
                    .cloned()
                    .collect();
                let safe_remove: BTreeSet<String> = added
                    .iter()
                    .filter(|t| expected.frames.iter().all(|f| !f.tags.contains(*t)))
                    .cloned()
                    .collect();
                if !safe_add.is_empty() || !safe_remove.is_empty() {
                    ops.push(RepairOp::PatchTags {
                        add: safe_add,
                        remove: safe_remove,
                    });
                }
            }
            DivergenceClass::DigestOnly { .. } => {
                need_digest_recompute = true;
            }
            DivergenceClass::TickShift { .. }
            | DivergenceClass::CounterDelta {
                constant_offset: None,
                ..
            }
            | DivergenceClass::Unclassified { .. } => {}
        }
    }

    if need_event_sort {
        let all_expected_sorted = expected
            .frames
            .iter()
            .all(|f| f.events.windows(2).all(|w| w[0] <= w[1]));
        if all_expected_sorted {
            ops.push(RepairOp::CanonicalSortEvents);
        } else {
            let mut frame_permutations = Vec::new();
            for (frame_index, (exp_frame, act_frame)) in expected
                .frames
                .iter()
                .zip(actual.frames.iter())
                .enumerate()
            {
                if exp_frame.events == act_frame.events {
                    continue;
                }
                let mut positions: BTreeMap<&str, VecDeque<usize>> = BTreeMap::new();
                for (idx, ev) in act_frame.events.iter().enumerate() {
                    positions.entry(ev.as_str()).or_default().push_back(idx);
                }
                let mut indices = Vec::with_capacity(exp_frame.events.len());
                let mut exact = exp_frame.events.len() == act_frame.events.len();
                if exact {
                    for ev in &exp_frame.events {
                        if let Some(src_idx) = positions
                            .get_mut(ev.as_str())
                            .and_then(VecDeque::pop_front)
                        {
                            indices.push(src_idx);
                        } else {
                            exact = false;
                            break;
                        }
                    }
                }
                if exact && indices.len() == act_frame.events.len() {
                    frame_permutations.push(EventFramePermutation {
                        frame_index,
                        indices,
                    });
                }
            }
            if !frame_permutations.is_empty() {
                ops.push(RepairOp::ReorderEvents { frame_permutations });
            }
        }
    }

    if need_digest_recompute
        || (expected_uses_canonical_digests && (any_digest_mismatch || !ops.is_empty()))
    {
        ops.push(RepairOp::RecomputeFrameDigests);
    }

    RepairPatch {
        schema_version: HYPER_ORACLE_REPAIR_SCHEMA_VERSION,
        sheet_id: expected.sheet_id.clone(),
        ops,
    }
}

fn extrapolate_frame(base: &OracleFrame, prev: &OracleFrame, steps: i64, tick: u64) -> OracleFrame {
    let mut scalars = BTreeMap::new();
    for (k, &b_val) in &base.scalars {
        let next_val = if let Some(&p_val) = prev.scalars.get(k) {
            canonical_f64(b_val + (b_val - p_val) * (steps as f64))
        } else {
            canonical_f64(b_val)
        };
        scalars.insert(k.clone(), next_val);
    }

    let mut counters = BTreeMap::new();
    for (k, &b_val) in &base.counters {
        let next_val = if let Some(&p_val) = prev.counters.get(k) {
            let step_delta = b_val.saturating_sub(p_val);
            b_val.saturating_add(step_delta.saturating_mul(steps))
        } else {
            b_val
        };
        counters.insert(k.clone(), next_val);
    }

    let mut out = OracleFrame {
        tick,
        state_digest: base.state_digest,
        scalars,
        counters,
        tags: base.tags.clone(),
        events: base.events.clone(),
    };
    out.state_digest = compute_canonical_frame_digest(&out);
    out
}

fn apply_shift_trace_ticks(trace: &mut OracleTrace, lag_frames: i64) {
    let len = trace.frames.len();
    if len == 0 || lag_frames == 0 {
        return;
    }

    let orig_frames = trace.frames.clone();
    let orig_ticks: Vec<u64> = orig_frames.iter().map(|f| f.tick).collect();
    let mut shifted = Vec::with_capacity(len);

    for (idx, &tick) in orig_ticks.iter().enumerate() {
        let src_i = (idx as i128) + i128::from(lag_frames);
        let len_i128 = len as i128;
        if src_i >= 0 && src_i < len_i128 {
            let mut frame = orig_frames[src_i as usize].clone();
            frame.tick = tick;
            shifted.push(frame);
        } else if src_i >= len_i128 {
            // Extrapolate forward from the last two available frames.
            let steps = (src_i - (len_i128 - 1)).clamp(0, i128::from(i64::MAX)) as i64;
            let last = &orig_frames[len - 1];
            let prev = if len >= 2 {
                &orig_frames[len - 2]
            } else {
                last
            };
            shifted.push(extrapolate_frame(last, prev, steps, tick));
        } else {
            // Extrapolate backward from the first two available frames.
            let steps = (-src_i).clamp(0, i128::from(i64::MAX)) as i64;
            let first = &orig_frames[0];
            let second = if len >= 2 { &orig_frames[1] } else { first };
            shifted.push(extrapolate_frame(first, second, steps, tick));
        }
    }

    trace.frames = shifted;
}

/// Applies a [`RepairPatch`] purely and deterministically to `actual`, returning a new
/// repaired [`OracleTrace`] without mutating `actual` or inspecting `expected`.
#[must_use]
pub fn apply_trace_repair(actual: &OracleTrace, patch: &RepairPatch) -> OracleTrace {
    let mut repaired = actual.clone();

    for op in &patch.ops {
        match op {
            RepairOp::ScaleScalar { key, factor } => {
                if factor.is_finite() {
                    for frame in &mut repaired.frames {
                        if let Some(val) = frame.scalars.get_mut(key) {
                            *val = canonical_f64(*val * *factor);
                        }
                    }
                }
            }
            RepairOp::OffsetScalar { key, offset } => {
                if offset.is_finite() {
                    for frame in &mut repaired.frames {
                        if let Some(val) = frame.scalars.get_mut(key) {
                            *val = canonical_f64(*val + *offset);
                        }
                    }
                }
            }
            RepairOp::AffineScalar { key, scale, offset } => {
                if scale.is_finite() && offset.is_finite() {
                    for frame in &mut repaired.frames {
                        if let Some(val) = frame.scalars.get_mut(key) {
                            *val = canonical_f64(*val * *scale + *offset);
                        }
                    }
                }
            }
            RepairOp::ClampScalar {
                key,
                min_bound,
                max_bound,
            } => {
                for frame in &mut repaired.frames {
                    if let Some(val) = frame.scalars.get_mut(key) {
                        *val = apply_clamp(*val, *min_bound, *max_bound);
                    }
                }
            }
            RepairOp::ShiftTraceTicks { lag_frames } => {
                apply_shift_trace_ticks(&mut repaired, *lag_frames);
            }
            RepairOp::OffsetFrameTicks { delta_ticks } => {
                for frame in &mut repaired.frames {
                    let next = (frame.tick as i128) + i128::from(*delta_ticks);
                    frame.tick = next.clamp(0, i128::from(u64::MAX)) as u64;
                }
            }
            RepairOp::TruncateFrames { len } => {
                repaired.frames.truncate(*len);
            }
            RepairOp::CanonicalSortEvents => {
                for frame in &mut repaired.frames {
                    frame.events.sort();
                }
            }
            RepairOp::ReorderEvents { frame_permutations } => {
                for perm in frame_permutations {
                    let Some(frame) = repaired.frames.get_mut(perm.frame_index) else {
                        continue;
                    };
                    let len = frame.events.len();
                    if perm.indices.len() != len {
                        continue;
                    }
                    let mut seen = vec![false; len];
                    let is_bijection = perm.indices.iter().all(|&src| {
                        if src < len && !seen[src] {
                            seen[src] = true;
                            true
                        } else {
                            false
                        }
                    });
                    if !is_bijection {
                        continue;
                    }
                    frame.events = perm
                        .indices
                        .iter()
                        .map(|&src| frame.events[src].clone())
                        .collect();
                }
            }
            RepairOp::RecomputeFrameDigests => {
                for frame in &mut repaired.frames {
                    frame.state_digest = compute_canonical_frame_digest(frame);
                }
            }
            RepairOp::OffsetCounter { key, delta } => {
                for frame in &mut repaired.frames {
                    if let Some(val) = frame.counters.get_mut(key) {
                        *val = val.saturating_add(*delta);
                    }
                }
            }
            RepairOp::InsertDefaultScalar { key, value } => {
                if value.is_finite() {
                    for frame in &mut repaired.frames {
                        frame
                            .scalars
                            .entry(key.clone())
                            .or_insert_with(|| canonical_f64(*value));
                    }
                }
            }
            RepairOp::InsertDefaultCounter { key, value } => {
                for frame in &mut repaired.frames {
                    frame.counters.entry(key.clone()).or_insert(*value);
                }
            }
            RepairOp::RemoveExtraKey { key, channel } => match channel {
                ChannelKind::Scalar => {
                    for frame in &mut repaired.frames {
                        frame.scalars.remove(key);
                    }
                }
                ChannelKind::Counter => {
                    for frame in &mut repaired.frames {
                        frame.counters.remove(key);
                    }
                }
                _ => {}
            },
            RepairOp::PatchTags { add, remove } => {
                for frame in &mut repaired.frames {
                    for t in remove {
                        frame.tags.remove(t);
                    }
                    for t in add {
                        frame.tags.insert(t.clone());
                    }
                }
            }
        }
    }

    repaired
}

/// Closed-loop verification receipt proving whether applying a synthesized [`RepairPatch`]
/// eliminates all trace divergences under `foreplay_ir::oracle_trace::diff_traces`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RepairVerificationReceipt {
    pub schema_version: u32,
    pub sheet_id: String,
    pub diagnosis: TraceDiagnosis,
    pub patch: RepairPatch,
    pub verified_zero_divergence: bool,
    pub before_divergences: usize,
    pub after_divergences: usize,
    pub before_max_scalar_delta: f64,
    pub after_max_scalar_delta: f64,
    pub before_trace_digest: u64,
    pub after_trace_digest: u64,
    pub receipt_digest: u64,
}

impl RepairVerificationReceipt {
    /// Computes a deterministic 64-bit FNV-1a digest over all receipt fields
    /// (excluding `receipt_digest`).
    #[must_use]
    pub fn compute_receipt_digest(&self) -> u64 {
        let mut h = FNV1A_OFFSET_BASIS;
        h = fnv1a_u32(h, self.schema_version);
        h = fnv1a_str(h, &self.sheet_id);
        h = fnv1a_bytes(h, &[u8::from(self.verified_zero_divergence)]);
        h = fnv1a_u64(h, self.before_divergences as u64);
        h = fnv1a_u64(h, self.after_divergences as u64);
        h = fnv1a_u64(h, canonical_f64_bits(self.before_max_scalar_delta));
        h = fnv1a_u64(h, canonical_f64_bits(self.after_max_scalar_delta));
        h = fnv1a_u64(h, self.before_trace_digest);
        h = fnv1a_u64(h, self.after_trace_digest);
        if let Some(ref cls) = self.diagnosis.primary_class {
            h = fnv1a_str(h, cls.kind_name());
        }
        h = fnv1a_u64(h, self.patch.ops.len() as u64);
        if let Ok(patch_json) = serde_json::to_string(&self.patch) {
            h = fnv1a_str(h, &patch_json);
        }
        h
    }

    /// Serializes this receipt to deterministic canonical JSON.
    pub fn to_canonical_json(&self) -> Result<String, serde_json::Error> {
        let mut canonical = self.clone();
        canonical.receipt_digest = canonical.compute_receipt_digest();
        serde_json::to_string(&canonical)
    }
}

/// Applies `patch` to `actual` and verifies the resulting trace against `expected` using
/// `foreplay_ir::oracle_trace::diff_traces` + [`extract_divergence_series`].
#[must_use]
pub fn verify_closed_loop_repair(
    expected: &OracleTrace,
    actual: &OracleTrace,
    patch: &RepairPatch,
    tolerance: impl Into<BatchDiffTolerance>,
) -> RepairVerificationReceipt {
    let tol = tolerance.into();
    let before_series = extract_divergence_series(expected, actual, tol);
    let diagnosis = diagnose_trace_divergence(expected, actual, tol);
    let before_trace_digest = actual.trace_digest();

    let repaired = apply_trace_repair(actual, patch);
    let after_trace_digest = repaired.trace_digest();
    let after_series = extract_divergence_series(expected, &repaired, tol);
    let oracle_report = diff_traces(expected, &repaired, tol.to_oracle_tolerance());

    let verified_zero_divergence = if tol.validate().is_err() {
        false
    } else if tol.rel_tol == 0.0 {
        oracle_report.passed && after_series.total_divergences == 0
    } else {
        after_series.total_divergences == 0
    };

    let mut receipt = RepairVerificationReceipt {
        schema_version: HYPER_ORACLE_REPAIR_SCHEMA_VERSION,
        sheet_id: expected.sheet_id.clone(),
        diagnosis,
        patch: patch.clone(),
        verified_zero_divergence,
        before_divergences: before_series.total_divergences,
        after_divergences: after_series.total_divergences,
        before_max_scalar_delta: before_series.max_scalar_delta,
        after_max_scalar_delta: after_series.max_scalar_delta,
        before_trace_digest,
        after_trace_digest,
        receipt_digest: 0,
    };
    receipt.receipt_digest = receipt.compute_receipt_digest();
    receipt
}

/// Full closed-loop pipeline: diagnoses every divergence between `expected` and `actual`,
/// synthesizes the minimal ordered [`RepairPatch`], applies it to `actual`, and re-runs
/// `foreplay_ir::oracle_trace::diff_traces` to emit a verified [`RepairVerificationReceipt`].
#[must_use]
pub fn synthesize_and_verify_repair(
    expected: &OracleTrace,
    actual: &OracleTrace,
    tolerance: impl Into<BatchDiffTolerance>,
) -> RepairVerificationReceipt {
    let tol = tolerance.into();
    let patch = synthesize_repair_plan(expected, actual, tol);
    verify_closed_loop_repair(expected, actual, &patch, tol)
}

// =============================================================================
// Parameter-Space Closed-Loop Auto-Tuner (Levenberg-Marquardt + Coordinate Search)
// =============================================================================

/// Live parameterized trace harness supporting closed-loop parameter-space auto-repair.
pub trait RepairableTraceHarness {
    /// Canonical sheet identifier for the harness.
    fn sheet_id(&self) -> &str;

    /// Executes the harness deterministically under `params` and emits an [`OracleTrace`].
    fn run_with_params(&self, params: &BTreeMap<String, f64>) -> OracleTrace;
}

/// Configuration for [`auto_repair_harness_params`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParamAutoRepairConfig {
    /// Maximum outer optimization iterations.
    pub max_iterations: usize,
    /// Relative finite-difference step size (`h_j = fd_step * max(|p_j|, 1.0)`).
    pub fd_step: f64,
    /// Target maximum scalar residual for early termination.
    pub target_max_scalar_delta: f64,
    /// Optional per-parameter inclusive `(min, max)` bounds.
    pub param_bounds: BTreeMap<String, (f64, f64)>,
    /// Final verification tolerance used in `foreplay_ir::oracle_trace::diff_traces`.
    pub verify_tolerance: BatchDiffTolerance,
}

impl Default for ParamAutoRepairConfig {
    fn default() -> Self {
        Self {
            max_iterations: 48,
            fd_step: 1e-6,
            target_max_scalar_delta: 1e-9,
            param_bounds: BTreeMap::new(),
            verify_tolerance: BatchDiffTolerance::new(1e-6, 0.0),
        }
    }
}

/// Deterministic receipt emitted by [`auto_repair_harness_params`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParamAutoRepairReceipt {
    pub schema_version: u32,
    pub sheet_id: String,
    pub initial_params: BTreeMap<String, f64>,
    pub repaired_params: BTreeMap<String, f64>,
    pub iterations: usize,
    pub harness_evaluations: usize,
    pub before_max_scalar_delta: f64,
    pub after_max_scalar_delta: f64,
    pub before_rmse: f64,
    pub after_rmse: f64,
    pub converged: bool,
    pub verified_zero_divergence: bool,
    pub before_trace_digest: u64,
    pub after_trace_digest: u64,
    pub receipt_digest: u64,
}

impl ParamAutoRepairReceipt {
    /// Computes a deterministic 64-bit FNV-1a digest over this parameter-repair receipt.
    #[must_use]
    pub fn compute_receipt_digest(&self) -> u64 {
        let mut h = FNV1A_OFFSET_BASIS;
        h = fnv1a_u32(h, self.schema_version);
        h = fnv1a_str(h, &self.sheet_id);
        h = fnv1a_u64(h, self.iterations as u64);
        h = fnv1a_u64(h, self.harness_evaluations as u64);
        h = fnv1a_bytes(h, &[u8::from(self.converged)]);
        h = fnv1a_bytes(h, &[u8::from(self.verified_zero_divergence)]);
        h = fnv1a_u64(h, canonical_f64_bits(self.before_max_scalar_delta));
        h = fnv1a_u64(h, canonical_f64_bits(self.after_max_scalar_delta));
        h = fnv1a_u64(h, self.before_trace_digest);
        h = fnv1a_u64(h, self.after_trace_digest);
        h = fnv1a_u64(h, self.repaired_params.len() as u64);
        for (k, &v) in &self.repaired_params {
            h = fnv1a_str(h, k);
            h = fnv1a_u64(h, canonical_f64_bits(v));
        }
        h
    }
}

fn clamp_param(name: &str, value: f64, bounds: &BTreeMap<String, (f64, f64)>) -> f64 {
    if let Some(&(lo, hi)) = bounds.get(name)
        && lo.is_finite()
        && hi.is_finite()
        && lo <= hi
    {
        return value.clamp(lo, hi);
    }
    value
}

fn extract_residuals(expected: &OracleTrace, actual: &OracleTrace) -> Option<(Vec<f64>, f64, f64)> {
    if expected.frames.len() != actual.frames.len() {
        return None;
    }
    let common_len = expected.frames.len();
    let mut residuals = Vec::new();
    let mut max_abs = 0.0_f64;
    let mut sum_sq = 0.0_f64;

    for idx in 0..common_len {
        let exp = &expected.frames[idx];
        let act = &actual.frames[idx];
        for (key, &ev) in &exp.scalars {
            let &av = act.scalars.get(key)?;
            if !ev.is_finite() || !av.is_finite() {
                return None;
            }
            let r = av - ev;
            if !r.is_finite() {
                return None;
            }
            let ar = r.abs();
            if ar > max_abs {
                max_abs = ar;
            }
            sum_sq += r * r;
            residuals.push(r);
        }
    }

    if !sum_sq.is_finite() {
        return None;
    }
    let rmse = if residuals.is_empty() {
        0.0
    } else {
        (sum_sq / (residuals.len() as f64)).sqrt()
    };
    Some((residuals, max_abs, rmse))
}

/// Solves `A * x = b` deterministically via Gaussian elimination with partial pivoting.
fn solve_linear_system(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    if n == 0 || a.len() != n {
        return None;
    }

    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_val = a[col][col].abs();
        for (row, row_vec) in a.iter().enumerate().skip(col + 1) {
            let cand = row_vec[col].abs();
            if cand > pivot_val {
                pivot_val = cand;
                pivot_row = row;
            }
        }
        if !pivot_val.is_finite() || pivot_val < 1e-18 {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }

        let diag = a[col][col];
        let b_pivot = b[col];
        let (head, tail) = a.split_at_mut(col + 1);
        let pivot_row = &head[col];
        for (row_slice, b_row) in tail.iter_mut().zip(b[(col + 1)..n].iter_mut()) {
            let factor = row_slice[col] / diag;
            if !factor.is_finite() {
                return None;
            }
            row_slice[col] = 0.0;
            for (dst, &piv) in row_slice[(col + 1)..n]
                .iter_mut()
                .zip(pivot_row[(col + 1)..n].iter())
            {
                *dst -= factor * piv;
            }
            *b_row -= factor * b_pivot;
        }
    }

    let mut x = vec![0.0_f64; n];
    for row in (0..n).rev() {
        let mut sum = b[row];
        for k in (row + 1)..n {
            sum -= a[row][k] * x[k];
        }
        let val = sum / a[row][row];
        if !val.is_finite() {
            return None;
        }
        x[row] = val;
    }
    Some(x)
}

/// Deterministic parameter-space closed-loop auto-tuner.
///
/// Given a live [`RepairableTraceHarness`] and an initial perturbed parameter vector, uses
/// central-difference Levenberg-Marquardt (damped Gauss-Newton) with deterministic
/// coordinate refinement fallback to recover the exact UE 5.8 reference parameter vector
/// and prove zero divergence via `foreplay_ir::oracle_trace::diff_traces`.
#[must_use]
pub fn auto_repair_harness_params<H: RepairableTraceHarness>(
    harness: &H,
    expected: &OracleTrace,
    initial_params: &BTreeMap<String, f64>,
    config: &ParamAutoRepairConfig,
) -> ParamAutoRepairReceipt {
    let param_names: Vec<String> = initial_params.keys().cloned().collect();
    let p = param_names.len();

    let mut current_params = BTreeMap::new();
    let mut all_initial_finite = true;
    for (k, &v) in initial_params {
        if !v.is_finite() {
            all_initial_finite = false;
        }
        current_params.insert(k.clone(), clamp_param(k, v, &config.param_bounds));
    }

    let mut harness_evaluations = 0_usize;
    let initial_trace = harness.run_with_params(&current_params);
    harness_evaluations += 1;
    let before_trace_digest = initial_trace.trace_digest();

    let initial_eval = extract_residuals(expected, &initial_trace);
    let (mut current_residuals, mut current_max_delta, mut current_rmse) = match initial_eval {
        Some(res) => res,
        None => {
            let mut receipt = ParamAutoRepairReceipt {
                schema_version: HYPER_ORACLE_REPAIR_SCHEMA_VERSION,
                sheet_id: harness.sheet_id().to_string(),
                initial_params: initial_params.clone(),
                repaired_params: current_params,
                iterations: 0,
                harness_evaluations,
                before_max_scalar_delta: f64::MAX,
                after_max_scalar_delta: f64::MAX,
                before_rmse: f64::MAX,
                after_rmse: f64::MAX,
                converged: false,
                verified_zero_divergence: false,
                before_trace_digest,
                after_trace_digest: before_trace_digest,
                receipt_digest: 0,
            };
            receipt.receipt_digest = receipt.compute_receipt_digest();
            return receipt;
        }
    };

    let before_max_scalar_delta = current_max_delta;
    let before_rmse = current_rmse;
    let mut current_loss: f64 = 0.5 * current_residuals.iter().map(|r| r * r).sum::<f64>();
    let mut best_trace = initial_trace;
    let mut iterations = 0_usize;

    let fd_step = if config.fd_step.is_finite() && config.fd_step > 0.0 {
        config.fd_step
    } else {
        1e-6
    };
    let target_delta =
        if config.target_max_scalar_delta.is_finite() && config.target_max_scalar_delta >= 0.0 {
            config.target_max_scalar_delta
        } else {
            1e-9
        };

    if all_initial_finite && p > 0 && !current_residuals.is_empty() {
        let mut lambda = 1e-6_f64;
        let m = current_residuals.len();

        for iter in 0..config.max_iterations {
            if current_max_delta <= target_delta {
                break;
            }
            iterations = iter + 1;

            // 1. Estimate Jacobian J (m x p) via central finite differences.
            let mut jac_cols: Vec<Vec<f64>> = Vec::with_capacity(p);
            for name in &param_names {
                let base_val = current_params[name];
                let h = fd_step * base_val.abs().max(1.0);
                let val_plus = clamp_param(name, base_val + h, &config.param_bounds);
                let val_minus = clamp_param(name, base_val - h, &config.param_bounds);

                let mut params_plus = current_params.clone();
                params_plus.insert(name.clone(), val_plus);
                let trace_plus = harness.run_with_params(&params_plus);
                harness_evaluations += 1;
                let res_plus = extract_residuals(expected, &trace_plus);

                let mut params_minus = current_params.clone();
                params_minus.insert(name.clone(), val_minus);
                let trace_minus = harness.run_with_params(&params_minus);
                harness_evaluations += 1;
                let res_minus = extract_residuals(expected, &trace_minus);

                let mut col = vec![0.0_f64; m];
                match (res_plus, res_minus) {
                    (Some((rp, _, _)), Some((rm, _, _)))
                        if rp.len() == m
                            && rm.len() == m
                            && (val_plus - val_minus).abs() > 1e-18 =>
                    {
                        let span = val_plus - val_minus;
                        for i in 0..m {
                            col[i] = (rp[i] - rm[i]) / span;
                        }
                    }
                    (Some((rp, _, _)), _)
                        if rp.len() == m && (val_plus - base_val).abs() > 1e-18 =>
                    {
                        let span = val_plus - base_val;
                        for i in 0..m {
                            col[i] = (rp[i] - current_residuals[i]) / span;
                        }
                    }
                    (_, Some((rm, _, _)))
                        if rm.len() == m && (base_val - val_minus).abs() > 1e-18 =>
                    {
                        let span = base_val - val_minus;
                        for i in 0..m {
                            col[i] = (current_residuals[i] - rm[i]) / span;
                        }
                    }
                    _ => {}
                }
                jac_cols.push(col);
            }

            // 2. Form normal equations: (J^T J) and gradient g = J^T r.
            let mut jtj = vec![vec![0.0_f64; p]; p];
            let mut grad = vec![0.0_f64; p];
            for a in 0..p {
                let mut g_sum = 0.0_f64;
                for i in 0..m {
                    g_sum += jac_cols[a][i] * current_residuals[i];
                }
                grad[a] = g_sum;
                for b in a..p {
                    let dot: f64 = jac_cols[a]
                        .iter()
                        .zip(jac_cols[b].iter())
                        .map(|(&ja, &jb)| ja * jb)
                        .sum();
                    jtj[a][b] = dot;
                    jtj[b][a] = dot;
                }
            }

            // 3. Levenberg-Marquardt damped solve with backtracking.
            let mut accepted = false;
            let mut trial_lambda = lambda;
            for _ in 0..10 {
                let mut damped = jtj.clone();
                let mut neg_grad = vec![0.0_f64; p];
                for a in 0..p {
                    let diag_scale = damped[a][a].abs().max(1e-8);
                    damped[a][a] += trial_lambda * diag_scale;
                    neg_grad[a] = -grad[a];
                }

                if let Some(step) = solve_linear_system(damped, neg_grad) {
                    let mut cand_params = current_params.clone();
                    let mut moved = false;
                    for (idx, name) in param_names.iter().enumerate() {
                        let old_v = current_params[name];
                        let new_v = clamp_param(name, old_v + step[idx], &config.param_bounds);
                        if (new_v - old_v).abs() > 0.0 {
                            moved = true;
                        }
                        cand_params.insert(name.clone(), new_v);
                    }

                    if moved {
                        let cand_trace = harness.run_with_params(&cand_params);
                        harness_evaluations += 1;
                        if let Some((cand_res, cand_max, cand_rmse)) =
                            extract_residuals(expected, &cand_trace)
                        {
                            let cand_loss: f64 = 0.5 * cand_res.iter().map(|r| r * r).sum::<f64>();
                            if cand_res.len() == m
                                && cand_loss.is_finite()
                                && cand_loss < current_loss
                            {
                                current_params = cand_params;
                                current_residuals = cand_res;
                                current_max_delta = cand_max;
                                current_rmse = cand_rmse;
                                current_loss = cand_loss;
                                best_trace = cand_trace;
                                lambda = (trial_lambda * 0.25).max(1e-12);
                                accepted = true;
                                break;
                            }
                        }
                    }
                }
                trial_lambda = (trial_lambda * 10.0).min(1e12);
            }

            // 4. Deterministic coordinate refinement fallback when LM stalls on non-smooth regions.
            if !accepted {
                let mut coord_improved = false;
                for name in &param_names {
                    let base_val = current_params[name];
                    let mut step_mag = base_val.abs().max(1.0) * 0.05;
                    for _ in 0..8 {
                        type CoordCandidate =
                            (f64, BTreeMap<String, f64>, Vec<f64>, f64, f64, OracleTrace);
                        let mut best_local: Option<CoordCandidate> = None;
                        for dir in [-1.0_f64, 1.0_f64] {
                            let cand_val =
                                clamp_param(name, base_val + dir * step_mag, &config.param_bounds);
                            if (cand_val - base_val).abs() <= 1e-15 {
                                continue;
                            }
                            let mut cand_params = current_params.clone();
                            cand_params.insert(name.clone(), cand_val);
                            let cand_trace = harness.run_with_params(&cand_params);
                            harness_evaluations += 1;
                            if let Some((cand_res, cand_max, cand_rmse)) =
                                extract_residuals(expected, &cand_trace)
                            {
                                let cand_loss: f64 =
                                    0.5 * cand_res.iter().map(|r| r * r).sum::<f64>();
                                if cand_res.len() != m || !cand_loss.is_finite() {
                                    continue;
                                }
                                let better = match &best_local {
                                    None => cand_loss < current_loss,
                                    Some((best_loss, ..)) => cand_loss < *best_loss,
                                };
                                if better {
                                    best_local = Some((
                                        cand_loss,
                                        cand_params,
                                        cand_res,
                                        cand_max,
                                        cand_rmse,
                                        cand_trace,
                                    ));
                                }
                            }
                        }
                        if let Some((loss, params, res, max_d, rmse, trace)) = best_local {
                            current_loss = loss;
                            current_params = params;
                            current_residuals = res;
                            current_max_delta = max_d;
                            current_rmse = rmse;
                            best_trace = trace;
                            coord_improved = true;
                            break;
                        }
                        step_mag *= 0.25;
                    }
                }
                if !coord_improved {
                    break;
                }
            }
        }
    }

    let after_trace_digest = best_trace.trace_digest();
    let verify_tol = config.verify_tolerance;
    let after_series = extract_divergence_series(expected, &best_trace, verify_tol);
    let oracle_diff = diff_traces(expected, &best_trace, verify_tol.to_oracle_tolerance());

    let verified_zero_divergence = if verify_tol.validate().is_err() {
        false
    } else if verify_tol.rel_tol == 0.0 {
        oracle_diff.passed && after_series.total_divergences == 0
    } else {
        after_series.total_divergences == 0
    };
    let converged = current_max_delta <= target_delta || verified_zero_divergence;

    let mut receipt = ParamAutoRepairReceipt {
        schema_version: HYPER_ORACLE_REPAIR_SCHEMA_VERSION,
        sheet_id: harness.sheet_id().to_string(),
        initial_params: initial_params.clone(),
        repaired_params: current_params,
        iterations,
        harness_evaluations,
        before_max_scalar_delta,
        after_max_scalar_delta: current_max_delta,
        before_rmse,
        after_rmse: current_rmse,
        converged,
        verified_zero_divergence,
        before_trace_digest,
        after_trace_digest,
        receipt_digest: 0,
    };
    receipt.receipt_digest = receipt.compute_receipt_digest();
    receipt
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_trace(sheet_id: &str, frames: usize) -> OracleTrace {
        let mut t = OracleTrace::new(sheet_id, 120, 42);
        for i in 0..frames {
            let x = (i as f64 + 1.0) * 1.25;
            let mut f = OracleFrame::new(i as u64, 0)
                .with_scalar("pos_x", x)
                .with_scalar("vel_z", 10.0 - 0.5 * (i as f64))
                .with_counter("ammo", 30 - i as i64)
                .with_tag("grounded")
                .with_event("attack_hit")
                .with_event("damage_applied");
            f.state_digest = compute_canonical_frame_digest(&f);
            t.push_frame(f);
        }
        t
    }

    fn recanon(t: &mut OracleTrace) {
        for f in &mut t.frames {
            f.state_digest = compute_canonical_frame_digest(f);
        }
    }

    #[test]
    fn closed_loop_diagnose_and_repair_covers_core_classes_and_aud_guards() {
        // Compound multi-fault: ScaleMismatch (100x cm->m) + OffsetBias + CounterDelta + EventReorder
        let mut actual = base_trace("sheet_6_hyper_fps", 16);
        let mut expected = actual.clone();
        for f in &mut expected.frames {
            let px = f.scalars["pos_x"];
            let vz = f.scalars["vel_z"];
            let ammo = f.counters["ammo"];
            f.scalars.insert("pos_x".to_string(), px * 100.0);
            f.scalars.insert("vel_z".to_string(), vz + 2.5);
            f.counters.insert("ammo".to_string(), ammo - 3);
        }
        actual.frames[1].events = vec!["damage_applied".to_string(), "attack_hit".to_string()];
        recanon(&mut expected);
        recanon(&mut actual);

        let receipt = synthesize_and_verify_repair(&expected, &actual, BatchDiffTolerance::EXACT);
        assert!(receipt.verified_zero_divergence);
        assert_eq!(receipt.after_divergences, 0);
        assert_eq!(receipt.after_trace_digest, expected.trace_digest());

        // ClampSaturation
        let mut exp_clamp = base_trace("sheet_clamp", 12);
        let mut act_clamp = exp_clamp.clone();
        for f in &mut exp_clamp.frames {
            let v = f.scalars["pos_x"].clamp(4.0, 10.0);
            f.scalars.insert("pos_x".to_string(), v);
        }
        recanon(&mut exp_clamp);
        recanon(&mut act_clamp);
        let clamp_rcpt =
            synthesize_and_verify_repair(&exp_clamp, &act_clamp, BatchDiffTolerance::EXACT);
        assert!(clamp_rcpt.verified_zero_divergence);

        // TickShift (pure header offset + frame lag)
        let mut act_tick = base_trace("sheet_tick", 8);
        let exp_tick = act_tick.clone();
        for f in &mut act_tick.frames {
            f.tick += 5;
        }
        let tick_rcpt =
            synthesize_and_verify_repair(&exp_tick, &act_tick, BatchDiffTolerance::EXACT);
        assert!(tick_rcpt.verified_zero_divergence);

        // AUD-5a/b/c: i64::MIN wrap, sum_xx=+inf, extreme manual ShiftTraceTicks
        let mut exp_i64 = base_trace("sheet_i64", 4);
        let mut act_i64 = exp_i64.clone();
        for (i, f) in exp_i64.frames.iter_mut().enumerate() {
            f.tick = i as u64;
        }
        for (i, f) in act_i64.frames.iter_mut().enumerate() {
            f.tick = (1_u64 << 63) + (i as u64);
        }
        let _ = synthesize_and_verify_repair(&exp_i64, &act_i64, BatchDiffTolerance::EXACT);

        let mut exp_big = OracleTrace::new("sheet_big", 120, 1);
        let mut act_big = OracleTrace::new("sheet_big", 120, 1);
        for (i, ev) in [1.0_f64, 5.0, 9.0].into_iter().enumerate() {
            let mut ef = OracleFrame::new(i as u64, 0).with_scalar("v", ev);
            ef.state_digest = compute_canonical_frame_digest(&ef);
            exp_big.push_frame(ef);
            let mut af = OracleFrame::new(i as u64, 0).with_scalar("v", 1e200);
            af.state_digest = compute_canonical_frame_digest(&af);
            act_big.push_frame(af);
        }
        let diag = diagnose_trace_divergence(&exp_big, &act_big, BatchDiffTolerance::EXACT);
        assert!(
            diag.channel_diagnoses
                .iter()
                .all(|d| !matches!(d.classification, DivergenceClass::ScaleMismatch { .. }))
        );

        let extreme = apply_trace_repair(
            &exp_tick,
            &RepairPatch {
                schema_version: HYPER_ORACLE_REPAIR_SCHEMA_VERSION,
                sheet_id: "sheet_tick".to_string(),
                ops: vec![RepairOp::ShiftTraceTicks {
                    lag_frames: i64::MIN,
                }],
            },
        );
        assert_eq!(extreme.frames.len(), exp_tick.frames.len());
    }

    #[test]
    fn lm_param_auto_tuner_recovers_coupled_nonlinear_params_and_guards_truncation() {
        struct BallisticHarness;
        impl RepairableTraceHarness for BallisticHarness {
            fn sheet_id(&self) -> &str {
                "sheet_lm_ballistic"
            }
            fn run_with_params(&self, params: &BTreeMap<String, f64>) -> OracleTrace {
                let g = params["gravity"];
                let drag = params["drag"];
                let scale = params["scale"];
                let n = if g < 1.0 || g > 30.0 { 2 } else { 12 };
                let mut trace = OracleTrace::new(self.sheet_id(), 120, 9);
                let mut y = 0.0_f64;
                let mut vy = 20.0_f64;
                let dt = 1.0 / 60.0;
                for i in 0..n {
                    vy = (vy - g * dt) * (1.0 - drag * dt);
                    y += vy * dt;
                    let mut f = OracleFrame::new(i as u64, 0)
                        .with_scalar("y", y * scale)
                        .with_scalar("vy", vy * scale);
                    f.state_digest = compute_canonical_frame_digest(&f);
                    trace.push_frame(f);
                }
                trace
            }
        }
        let target = BTreeMap::from([
            ("gravity".to_string(), 9.81_f64),
            ("drag".to_string(), 0.12_f64),
            ("scale".to_string(), 1.50_f64),
        ]);
        let initial = BTreeMap::from([
            ("gravity".to_string(), 12.0_f64),
            ("drag".to_string(), 0.25_f64),
            ("scale".to_string(), 1.10_f64),
        ]);
        let expected = BallisticHarness.run_with_params(&target);
        let cfg = ParamAutoRepairConfig {
            verify_tolerance: BatchDiffTolerance::new(1e-6, 0.0),
            ..ParamAutoRepairConfig::default()
        };
        let receipt = auto_repair_harness_params(&BallisticHarness, &expected, &initial, &cfg);
        assert!(receipt.verified_zero_divergence);
        assert!(receipt.after_max_scalar_delta < 1e-6);
        assert!((receipt.repaired_params["gravity"] - 9.81).abs() < 1e-5);
        assert!((receipt.repaired_params["drag"] - 0.12).abs() < 1e-5);
        assert!((receipt.repaired_params["scale"] - 1.50).abs() < 1e-5);
    }
}
