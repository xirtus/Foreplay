#![forbid(unsafe_code)]
//! Deterministic, machine-verifiable Hyper Oracle Trace primitive (`MPL-2.0`).
//!
//! Provides canonical frame recording, FNV-1a trace digests (with `-0.0` -> `+0.0`
//! canonicalization), strict finiteness enforcement, canonical JSON round-tripping,
//! tolerance-aware trace diffing with first-divergence pinpointing, and a reusable
//! [`SpecSheetHarness`] determinism verifier.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use serde::ser::SerializeMap;
use serde::{Deserialize, Serialize, Serializer};

/// Canonical schema version for [`OracleTrace`] payloads.
pub const ORACLE_TRACE_SCHEMA_VERSION: u32 = 1;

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
fn fnv1a_str(hash: u64, s: &str) -> u64 {
    let hash = fnv1a_bytes(hash, &(s.len() as u64).to_le_bytes());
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

/// A single tick snapshot captured inside an [`OracleTrace`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OracleFrame {
    pub tick: u64,
    pub state_digest: u64,
    pub scalars: BTreeMap<String, f64>,
    pub counters: BTreeMap<String, i64>,
    pub tags: BTreeSet<String>,
    pub events: Vec<String>,
}

impl OracleFrame {
    /// Creates an empty oracle frame for `tick` with its solver `state_digest`.
    #[must_use]
    pub fn new(tick: u64, state_digest: u64) -> Self {
        Self {
            tick,
            state_digest,
            scalars: BTreeMap::new(),
            counters: BTreeMap::new(),
            tags: BTreeSet::new(),
            events: Vec::new(),
        }
    }

    /// Inserts or replaces a named scalar measurement.
    #[must_use]
    pub fn with_scalar(mut self, key: impl Into<String>, value: f64) -> Self {
        self.scalars.insert(key.into(), value);
        self
    }

    /// Inserts or replaces a named integer counter.
    #[must_use]
    pub fn with_counter(mut self, key: impl Into<String>, value: i64) -> Self {
        self.counters.insert(key.into(), value);
        self
    }

    /// Adds a state tag to the frame's sorted tag set.
    #[must_use]
    pub fn with_tag(mut self, tag: impl Into<String>) -> Self {
        self.tags.insert(tag.into());
        self
    }

    /// Appends an ordered event label to the frame.
    #[must_use]
    pub fn with_event(mut self, event: impl Into<String>) -> Self {
        self.events.push(event.into());
        self
    }

    /// Rejects any `NaN` or `±Inf` scalar in this frame.
    pub fn assert_all_finite(&self) -> Result<(), String> {
        for (key, &value) in &self.scalars {
            if !value.is_finite() {
                return Err(format!(
                    "tick {}: non-finite scalar '{key}' = {value}",
                    self.tick
                ));
            }
        }
        Ok(())
    }

}

struct CanonicalScalarsRef<'a>(&'a BTreeMap<String, f64>);

impl Serialize for CanonicalScalarsRef<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (k, &v) in self.0 {
            map.serialize_entry(k, &canonical_f64(v))?;
        }
        map.end()
    }
}

#[derive(Serialize)]
struct CanonicalFrameRef<'a> {
    tick: u64,
    state_digest: u64,
    scalars: CanonicalScalarsRef<'a>,
    counters: &'a BTreeMap<String, i64>,
    tags: &'a BTreeSet<String>,
    events: &'a Vec<String>,
}

struct CanonicalFramesRef<'a>(&'a [OracleFrame]);

impl Serialize for CanonicalFramesRef<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for f in self.0 {
            seq.serialize_element(&CanonicalFrameRef {
                tick: f.tick,
                state_digest: f.state_digest,
                scalars: CanonicalScalarsRef(&f.scalars),
                counters: &f.counters,
                tags: &f.tags,
                events: &f.events,
            })?;
        }
        seq.end()
    }
}

#[derive(Serialize)]
struct CanonicalTraceRef<'a> {
    schema_version: u32,
    sheet_id: &'a str,
    hz: u32,
    seed: u64,
    frames: CanonicalFramesRef<'a>,
}

/// Complete deterministic trace emitted by a spec-sheet harness.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OracleTrace {
    pub schema_version: u32,
    pub sheet_id: String,
    pub hz: u32,
    pub seed: u64,
    pub frames: Vec<OracleFrame>,
}

impl OracleTrace {
    /// Creates an empty trace tagged with [`ORACLE_TRACE_SCHEMA_VERSION`].
    #[must_use]
    pub fn new(sheet_id: impl Into<String>, hz: u32, seed: u64) -> Self {
        Self {
            schema_version: ORACLE_TRACE_SCHEMA_VERSION,
            sheet_id: sheet_id.into(),
            hz,
            seed,
            frames: Vec::new(),
        }
    }

    /// Appends a frame to this trace.
    pub fn push_frame(&mut self, frame: OracleFrame) {
        self.frames.push(frame);
    }

    /// Builder helper appending a frame.
    #[must_use]
    pub fn with_frame(mut self, frame: OracleFrame) -> Self {
        self.frames.push(frame);
        self
    }

    /// Computes a deterministic 64-bit FNV-1a digest over all metadata and frames,
    /// canonicalizing `-0.0` to `+0.0`.
    #[must_use]
    pub fn trace_digest(&self) -> u64 {
        let mut h = FNV1A_OFFSET_BASIS;
        h = fnv1a_bytes(h, &self.schema_version.to_le_bytes());
        h = fnv1a_str(h, &self.sheet_id);
        h = fnv1a_bytes(h, &self.hz.to_le_bytes());
        h = fnv1a_bytes(h, &self.seed.to_le_bytes());
        h = fnv1a_bytes(h, &(self.frames.len() as u64).to_le_bytes());

        for frame in &self.frames {
            h = fnv1a_bytes(h, &frame.tick.to_le_bytes());
            h = fnv1a_bytes(h, &frame.state_digest.to_le_bytes());

            h = fnv1a_bytes(h, &(frame.scalars.len() as u64).to_le_bytes());
            for (k, &v) in &frame.scalars {
                h = fnv1a_str(h, k);
                h = fnv1a_bytes(h, &canonical_f64_bits(v).to_le_bytes());
            }

            h = fnv1a_bytes(h, &(frame.counters.len() as u64).to_le_bytes());
            for (k, &v) in &frame.counters {
                h = fnv1a_str(h, k);
                h = fnv1a_bytes(h, &v.to_le_bytes());
            }

            h = fnv1a_bytes(h, &(frame.tags.len() as u64).to_le_bytes());
            for tag in &frame.tags {
                h = fnv1a_str(h, tag);
            }

            h = fnv1a_bytes(h, &(frame.events.len() as u64).to_le_bytes());
            for ev in &frame.events {
                h = fnv1a_str(h, ev);
            }
        }
        h
    }

    /// Verifies that every scalar in every frame is finite.
    pub fn assert_all_finite(&self) -> Result<(), String> {
        for frame in &self.frames {
            frame.assert_all_finite()?;
        }
        Ok(())
    }

    /// Serializes this trace into deterministic, canonical JSON without cloning frames.
    ///
    /// Rejects non-finite scalars and normalizes `-0.0` to `+0.0`.
    pub fn to_json_canonical(&self) -> Result<String, String> {
        self.assert_all_finite()?;
        let view = CanonicalTraceRef {
            schema_version: self.schema_version,
            sheet_id: &self.sheet_id,
            hz: self.hz,
            seed: self.seed,
            frames: CanonicalFramesRef(&self.frames),
        };
        let mut buf = Vec::with_capacity(self.frames.len().saturating_mul(320).saturating_add(128));
        serde_json::to_writer(&mut buf, &view)
            .map_err(|err| format!("failed to serialize canonical oracle trace JSON: {err}"))?;
        String::from_utf8(buf)
            .map_err(|err| format!("canonical oracle trace JSON was not valid UTF-8: {err}"))
    }

    /// Parses an [`OracleTrace`] from canonical JSON and validates schema version and finiteness.
    ///
    /// Uses Rust's exact `str::parse::<f64>()` (Eisel-Lemire + fallback) rather than
    /// `serde_json`'s default approximate float parser, guaranteeing 0-ULP bit-exact
    /// round-trips across all finite `f64` values without extra crate features.
    pub fn from_json(src: &str) -> Result<Self, String> {
        let trace = exact_json::parse_oracle_trace(src)?;
        if trace.schema_version != ORACLE_TRACE_SCHEMA_VERSION {
            return Err(format!(
                "unsupported oracle trace schema_version {} (expected {ORACLE_TRACE_SCHEMA_VERSION})",
                trace.schema_version
            ));
        }
        trace.assert_all_finite()?;
        Ok(trace)
    }
}

/// Comparison tolerances applied by [`diff_traces`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OracleTolerance {
    /// Maximum allowed absolute difference between matching scalar values.
    /// When `0.0`, strict bit equality (after `-0.0` canonicalization) and exact
    /// per-frame `state_digest` parity are enforced.
    pub scalar_abs_eps: f64,
    /// Maximum allowed absolute tick drift (`|expected.tick - actual.tick|`).
    pub tick_window: u64,
}

impl Default for OracleTolerance {
    fn default() -> Self {
        Self {
            scalar_abs_eps: 1e-4,
            tick_window: 0,
        }
    }
}

impl OracleTolerance {
    /// Strict zero-tolerance comparison (`scalar_abs_eps = 0.0`, `tick_window = 0`).
    pub const EXACT: Self = Self {
        scalar_abs_eps: 0.0,
        tick_window: 0,
    };
}

/// Pinpoints the first field-level mismatch discovered by [`diff_traces`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OracleDivergence {
    pub tick: u64,
    pub field_path: String,
    pub expected: String,
    pub actual: String,
}

/// Structured diff report returned by [`diff_traces`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OracleDiffReport {
    pub sheet_id: String,
    pub passed: bool,
    pub matched_frames: usize,
    pub total_frames: usize,
    pub max_scalar_delta: f64,
    pub first_divergence: Option<OracleDivergence>,
}

/// Compares `expected` and `actual` traces under `tol`, reporting the first divergence
/// and worst scalar delta across all compared frames.
#[must_use]
pub fn diff_traces(
    expected: &OracleTrace,
    actual: &OracleTrace,
    tol: OracleTolerance,
) -> OracleDiffReport {
    let total_frames = expected.frames.len().max(actual.frames.len());
    let mut matched_frames = 0_usize;
    let mut max_scalar_delta = 0.0_f64;
    let mut first_divergence: Option<OracleDivergence> = None;

    let mut record_div = |tick: u64, field_path: String, exp: String, act: String| {
        if first_divergence.is_none() {
            first_divergence = Some(OracleDivergence {
                tick,
                field_path,
                expected: exp,
                actual: act,
            });
        }
    };

    if !tol.scalar_abs_eps.is_finite() || tol.scalar_abs_eps < 0.0 {
        record_div(
            0,
            "tolerance.scalar_abs_eps".to_string(),
            "finite >= 0.0".to_string(),
            format!("{}", tol.scalar_abs_eps),
        );
        return OracleDiffReport {
            sheet_id: expected.sheet_id.clone(),
            passed: false,
            matched_frames: 0,
            total_frames,
            max_scalar_delta,
            first_divergence,
        };
    }

    if expected.schema_version != actual.schema_version {
        record_div(
            0,
            "schema_version".to_string(),
            expected.schema_version.to_string(),
            actual.schema_version.to_string(),
        );
    }
    if expected.sheet_id != actual.sheet_id {
        record_div(
            0,
            "sheet_id".to_string(),
            expected.sheet_id.clone(),
            actual.sheet_id.clone(),
        );
    }
    if expected.hz != actual.hz {
        record_div(
            0,
            "hz".to_string(),
            expected.hz.to_string(),
            actual.hz.to_string(),
        );
    }

    let strict = tol.scalar_abs_eps == 0.0;
    let common_len = expected.frames.len().min(actual.frames.len());

    for idx in 0..common_len {
        let exp = &expected.frames[idx];
        let act = &actual.frames[idx];
        let mut frame_ok = true;

        // 1. Non-finite rejection on both traces.
        for (k, &v) in &exp.scalars {
            if !v.is_finite() {
                frame_ok = false;
                record_div(
                    exp.tick,
                    format!("scalars.{k}"),
                    format!("{v}"),
                    "finite".to_string(),
                );
            }
        }
        for (k, &v) in &act.scalars {
            if !v.is_finite() {
                frame_ok = false;
                record_div(
                    exp.tick,
                    format!("scalars.{k}"),
                    "finite".to_string(),
                    format!("{v}"),
                );
            }
        }

        // 2. Tick alignment.
        if exp.tick.abs_diff(act.tick) > tol.tick_window {
            frame_ok = false;
            record_div(
                exp.tick,
                "tick".to_string(),
                exp.tick.to_string(),
                act.tick.to_string(),
            );
        }

        // 3. Exact state digest parity when scalar_abs_eps == 0.0.
        if strict && exp.state_digest != act.state_digest {
            frame_ok = false;
            record_div(
                exp.tick,
                "state_digest".to_string(),
                format!("{:#018x}", exp.state_digest),
                format!("{:#018x}", act.state_digest),
            );
        }

        // 4. Zero-alloc sorted two-pointer merge over scalar keys.
        let mut exp_s = exp.scalars.iter().peekable();
        let mut act_s = act.scalars.iter().peekable();
        loop {
            match (exp_s.peek(), act_s.peek()) {
                (Some(&(ek, &ev)), Some(&(ak, &av))) => match ek.cmp(ak) {
                    Ordering::Equal => {
                        if ev.is_finite() && av.is_finite() {
                            let ev_c = canonical_f64(ev);
                            let av_c = canonical_f64(av);
                            let delta = (ev_c - av_c).abs();
                            if delta > max_scalar_delta {
                                max_scalar_delta = delta;
                            }
                            let diverged = if strict {
                                ev_c.to_bits() != av_c.to_bits()
                            } else {
                                delta > tol.scalar_abs_eps
                            };
                            if diverged {
                                frame_ok = false;
                                record_div(
                                    exp.tick,
                                    format!("scalars.{ek}"),
                                    format!("{ev_c}"),
                                    format!("{av_c}"),
                                );
                            }
                        }
                        exp_s.next();
                        act_s.next();
                    }
                    Ordering::Less => {
                        frame_ok = false;
                        record_div(
                            exp.tick,
                            format!("scalars.{ek}"),
                            format!("{ev}"),
                            "<missing>".to_string(),
                        );
                        exp_s.next();
                    }
                    Ordering::Greater => {
                        frame_ok = false;
                        record_div(
                            exp.tick,
                            format!("scalars.{ak}"),
                            "<missing>".to_string(),
                            format!("{av}"),
                        );
                        act_s.next();
                    }
                },
                (Some(&(ek, &ev)), None) => {
                    frame_ok = false;
                    record_div(
                        exp.tick,
                        format!("scalars.{ek}"),
                        format!("{ev}"),
                        "<missing>".to_string(),
                    );
                    exp_s.next();
                }
                (None, Some(&(ak, &av))) => {
                    frame_ok = false;
                    record_div(
                        exp.tick,
                        format!("scalars.{ak}"),
                        "<missing>".to_string(),
                        format!("{av}"),
                    );
                    act_s.next();
                }
                (None, None) => break,
            }
        }

        // 5. Zero-alloc sorted two-pointer merge over counter keys.
        let mut exp_c = exp.counters.iter().peekable();
        let mut act_c = act.counters.iter().peekable();
        loop {
            match (exp_c.peek(), act_c.peek()) {
                (Some(&(ek, &ev)), Some(&(ak, &av))) => match ek.cmp(ak) {
                    Ordering::Equal => {
                        if ev != av {
                            frame_ok = false;
                            record_div(
                                exp.tick,
                                format!("counters.{ek}"),
                                ev.to_string(),
                                av.to_string(),
                            );
                        }
                        exp_c.next();
                        act_c.next();
                    }
                    Ordering::Less => {
                        frame_ok = false;
                        record_div(
                            exp.tick,
                            format!("counters.{ek}"),
                            ev.to_string(),
                            "<missing>".to_string(),
                        );
                        exp_c.next();
                    }
                    Ordering::Greater => {
                        frame_ok = false;
                        record_div(
                            exp.tick,
                            format!("counters.{ak}"),
                            "<missing>".to_string(),
                            av.to_string(),
                        );
                        act_c.next();
                    }
                },
                (Some(&(ek, &ev)), None) => {
                    frame_ok = false;
                    record_div(
                        exp.tick,
                        format!("counters.{ek}"),
                        ev.to_string(),
                        "<missing>".to_string(),
                    );
                    exp_c.next();
                }
                (None, Some(&(ak, &av))) => {
                    frame_ok = false;
                    record_div(
                        exp.tick,
                        format!("counters.{ak}"),
                        "<missing>".to_string(),
                        av.to_string(),
                    );
                    act_c.next();
                }
                (None, None) => break,
            }
        }

        // 6. Exact tag set comparison.
        if exp.tags != act.tags {
            frame_ok = false;
            if let Some(tag) = exp.tags.symmetric_difference(&act.tags).next() {
                let in_exp = exp.tags.contains(tag);
                record_div(
                    exp.tick,
                    format!("tags.{tag}"),
                    if in_exp { "present" } else { "absent" }.to_string(),
                    if in_exp { "absent" } else { "present" }.to_string(),
                );
            }
        }

        // 7. Exact ordered event comparison.
        let min_ev = exp.events.len().min(act.events.len());
        for ev_idx in 0..min_ev {
            if exp.events[ev_idx] != act.events[ev_idx] {
                frame_ok = false;
                record_div(
                    exp.tick,
                    format!("events[{ev_idx}]"),
                    exp.events[ev_idx].clone(),
                    act.events[ev_idx].clone(),
                );
                break;
            }
        }
        if exp.events.len() != act.events.len() {
            frame_ok = false;
            record_div(
                exp.tick,
                "events.len".to_string(),
                exp.events.len().to_string(),
                act.events.len().to_string(),
            );
        }

        if frame_ok {
            matched_frames += 1;
        }
    }

    if expected.frames.len() != actual.frames.len() {
        let div_tick = expected
            .frames
            .get(common_len)
            .or_else(|| actual.frames.get(common_len))
            .map_or(common_len as u64, |f| f.tick);
        record_div(
            div_tick,
            "frames.len".to_string(),
            expected.frames.len().to_string(),
            actual.frames.len().to_string(),
        );
    }

    let passed = first_divergence.is_none() && matched_frames == total_frames;

    OracleDiffReport {
        sheet_id: expected.sheet_id.clone(),
        passed,
        matched_frames,
        total_frames,
        max_scalar_delta,
        first_divergence,
    }
}

/// Trait implemented by headless spec-sheet verification harnesses.
pub trait SpecSheetHarness {
    /// Canonical sheet identifier (e.g. `"sheet_6_hyper_fps"`).
    fn sheet_id(&self) -> &'static str;

    /// Runs the harness deterministically for `seed` and returns its recorded [`OracleTrace`].
    fn run_trace(&self, seed: u64) -> OracleTrace;
}

/// Runs `harness` twice for `seed`, verifying:
/// 1. All scalars are finite (`assert_all_finite`).
/// 2. Both runs produce identical [`OracleTrace::trace_digest`] and pass strict zero-tolerance diff.
/// 3. Canonical JSON serialization round-trips bit-identically.
pub fn verify_sheet_determinism_and_finiteness<H: SpecSheetHarness>(
    harness: &H,
    seed: u64,
) -> Result<OracleTrace, String> {
    let trace_a = harness.run_trace(seed);
    let trace_b = harness.run_trace(seed);

    if trace_a.sheet_id != harness.sheet_id() {
        return Err(format!(
            "harness sheet_id mismatch: trait returned '{}', trace recorded '{}'",
            harness.sheet_id(),
            trace_a.sheet_id
        ));
    }

    trace_a.assert_all_finite()?;
    trace_b.assert_all_finite()?;

    let digest_a = trace_a.trace_digest();
    let digest_b = trace_b.trace_digest();
    if digest_a != digest_b {
        return Err(format!(
            "non-deterministic trace digest for '{}': run1={digest_a:#018x} vs run2={digest_b:#018x}",
            trace_a.sheet_id
        ));
    }

    let diff = diff_traces(&trace_a, &trace_b, OracleTolerance::EXACT);
    if !diff.passed {
        return Err(format!(
            "strict self-diff failed for '{}': {:?}",
            trace_a.sheet_id, diff.first_divergence
        ));
    }

    let json = trace_a.to_json_canonical()?;
    let decoded = OracleTrace::from_json(&json)?;
    if decoded.trace_digest() != digest_a {
        return Err(format!(
            "canonical JSON round-trip altered trace digest for '{}': before={digest_a:#018x} after={:#018x}",
            trace_a.sheet_id,
            decoded.trace_digest()
        ));
    }
    let json_diff = diff_traces(&trace_a, &decoded, OracleTolerance::EXACT);
    if !json_diff.passed {
        return Err(format!(
            "canonical JSON round-trip diff failed for '{}': {:?}",
            trace_a.sheet_id, json_diff.first_divergence
        ));
    }

    Ok(trace_a)
}

mod exact_json {
    use std::borrow::Cow;
    use std::collections::{BTreeMap, BTreeSet};

    use super::{OracleFrame, OracleTrace};

    struct Parser<'a> {
        src: &'a str,
        bytes: &'a [u8],
        pos: usize,
    }

    impl<'a> Parser<'a> {
        fn new(src: &'a str) -> Self {
            Self {
                src,
                bytes: src.as_bytes(),
                pos: 0,
            }
        }

        fn skip_ws(&mut self) {
            while let Some(&b) = self.bytes.get(self.pos) {
                if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }

        fn peek(&mut self) -> Option<u8> {
            self.skip_ws();
            self.bytes.get(self.pos).copied()
        }

        fn expect_byte(&mut self, expected: u8) -> Result<(), String> {
            self.skip_ws();
            match self.bytes.get(self.pos).copied() {
                Some(b) if b == expected => {
                    self.pos += 1;
                    Ok(())
                }
                other => Err(format!(
                    "json parse error at byte {}: expected '{}', found {:?}",
                    self.pos,
                    expected as char,
                    other.map(|b| b as char)
                )),
            }
        }

        fn parse_hex4(&mut self) -> Result<u16, String> {
            if self.pos + 4 > self.bytes.len() {
                return Err(format!("truncated \\u escape at byte {}", self.pos));
            }
            let hex = &self.src[self.pos..self.pos + 4];
            self.pos += 4;
            u16::from_str_radix(hex, 16)
                .map_err(|_| format!("invalid \\u escape '{hex}' at byte {}", self.pos - 4))
        }

        fn parse_string_cow(&mut self) -> Result<Cow<'a, str>, String> {
            self.expect_byte(b'"')?;
            let start = self.pos;
            let mut out: Option<String> = None;
            let mut chunk_start = start;
            while self.pos < self.bytes.len() {
                let b = self.bytes[self.pos];
                if b == b'"' {
                    let tail = &self.src[chunk_start..self.pos];
                    self.pos += 1;
                    return match out {
                        None => Ok(Cow::Borrowed(tail)),
                        Some(mut buf) => {
                            buf.push_str(tail);
                            Ok(Cow::Owned(buf))
                        }
                    };
                }
                if b == b'\\' {
                    let buf = out.get_or_insert_with(String::new);
                    buf.push_str(&self.src[chunk_start..self.pos]);
                    self.pos += 1;
                    let esc = self
                        .bytes
                        .get(self.pos)
                        .copied()
                        .ok_or_else(|| format!("unterminated escape at byte {}", self.pos))?;
                    self.pos += 1;
                    match esc {
                        b'"' => buf.push('"'),
                        b'\\' => buf.push('\\'),
                        b'/' => buf.push('/'),
                        b'b' => buf.push('\u{0008}'),
                        b'f' => buf.push('\u{000C}'),
                        b'n' => buf.push('\n'),
                        b'r' => buf.push('\r'),
                        b't' => buf.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&code) {
                                if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err(format!(
                                        "unpaired high surrogate at byte {}",
                                        self.pos
                                    ));
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(format!(
                                        "invalid low surrogate at byte {}",
                                        self.pos - 4
                                    ));
                                }
                                let cp = 0x1_0000
                                    + ((u32::from(code) - 0xD800) << 10)
                                    + (u32::from(low) - 0xDC00);
                                char::from_u32(cp)
                                    .ok_or_else(|| format!("invalid unicode scalar {cp:#x}"))?
                            } else {
                                char::from_u32(u32::from(code))
                                    .ok_or_else(|| format!("invalid unicode escape {code:#x}"))?
                            };
                            buf.push(ch);
                        }
                        other => {
                            return Err(format!(
                                "invalid escape '\\{}' at byte {}",
                                other as char,
                                self.pos - 1
                            ));
                        }
                    }
                    chunk_start = self.pos;
                } else if b < 0x20 {
                    return Err(format!("unescaped control byte {b} at byte {}", self.pos));
                } else {
                    self.pos += 1;
                }
            }
            Err("unterminated JSON string".to_string())
        }

        fn parse_string(&mut self) -> Result<String, String> {
            self.parse_string_cow().map(Cow::into_owned)
        }

        fn parse_number_str(&mut self) -> Result<&'a str, String> {
            self.skip_ws();
            let start = self.pos;
            while let Some(&b) = self.bytes.get(self.pos) {
                if matches!(b, b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if self.pos == start {
                return Err(format!("expected JSON number at byte {start}"));
            }
            Ok(&self.src[start..self.pos])
        }

        fn parse_u32(&mut self) -> Result<u32, String> {
            let tok = self.parse_number_str()?;
            tok.parse::<u32>()
                .map_err(|err| format!("invalid u32 '{tok}': {err}"))
        }

        fn parse_u64(&mut self) -> Result<u64, String> {
            let tok = self.parse_number_str()?;
            tok.parse::<u64>()
                .map_err(|err| format!("invalid u64 '{tok}': {err}"))
        }

        fn parse_i64(&mut self) -> Result<i64, String> {
            let tok = self.parse_number_str()?;
            tok.parse::<i64>()
                .map_err(|err| format!("invalid i64 '{tok}': {err}"))
        }

        fn parse_f64(&mut self) -> Result<f64, String> {
            let tok = self.parse_number_str()?;
            let val = tok
                .parse::<f64>()
                .map_err(|err| format!("invalid f64 '{tok}': {err}"))?;
            if !val.is_finite() {
                return Err(format!("non-finite f64 '{tok}'"));
            }
            Ok(val)
        }

        fn parse_scalars_map(&mut self) -> Result<BTreeMap<String, f64>, String> {
            self.expect_byte(b'{')?;
            let mut map = BTreeMap::new();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(map);
            }
            loop {
                let k = self.parse_string()?;
                self.expect_byte(b':')?;
                let v = self.parse_f64()?;
                map.insert(k, v);
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => {
                        self.pos += 1;
                        return Ok(map);
                    }
                    other => {
                        return Err(format!(
                            "expected ',' or '}}' in scalars map at byte {}, got {:?}",
                            self.pos,
                            other.map(|b| b as char)
                        ));
                    }
                }
            }
        }

        fn parse_counters_map(&mut self) -> Result<BTreeMap<String, i64>, String> {
            self.expect_byte(b'{')?;
            let mut map = BTreeMap::new();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(map);
            }
            loop {
                let k = self.parse_string()?;
                self.expect_byte(b':')?;
                let v = self.parse_i64()?;
                map.insert(k, v);
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => {
                        self.pos += 1;
                        return Ok(map);
                    }
                    other => {
                        return Err(format!(
                            "expected ',' or '}}' in counters map at byte {}, got {:?}",
                            self.pos,
                            other.map(|b| b as char)
                        ));
                    }
                }
            }
        }

        fn parse_string_vec(&mut self) -> Result<Vec<String>, String> {
            self.expect_byte(b'[')?;
            let mut items = Vec::new();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(items);
            }
            loop {
                items.push(self.parse_string()?);
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b']') => {
                        self.pos += 1;
                        return Ok(items);
                    }
                    other => {
                        return Err(format!(
                            "expected ',' or ']' in string array at byte {}, got {:?}",
                            self.pos,
                            other.map(|b| b as char)
                        ));
                    }
                }
            }
        }

        fn parse_string_set(&mut self) -> Result<BTreeSet<String>, String> {
            self.expect_byte(b'[')?;
            let mut items = BTreeSet::new();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(items);
            }
            loop {
                items.insert(self.parse_string()?);
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b']') => {
                        self.pos += 1;
                        return Ok(items);
                    }
                    other => {
                        return Err(format!(
                            "expected ',' or ']' in string array at byte {}, got {:?}",
                            self.pos,
                            other.map(|b| b as char)
                        ));
                    }
                }
            }
        }

        fn parse_frame(&mut self) -> Result<OracleFrame, String> {
            self.expect_byte(b'{')?;
            let mut tick: Option<u64> = None;
            let mut state_digest: Option<u64> = None;
            let mut scalars: Option<BTreeMap<String, f64>> = None;
            let mut counters: Option<BTreeMap<String, i64>> = None;
            let mut tags: Option<BTreeSet<String>> = None;
            let mut events: Option<Vec<String>> = None;

            if self.peek() != Some(b'}') {
                loop {
                    let key = self.parse_string_cow()?;
                    self.expect_byte(b':')?;
                    match key.as_ref() {
                        "tick" => tick = Some(self.parse_u64()?),
                        "state_digest" => state_digest = Some(self.parse_u64()?),
                        "scalars" => scalars = Some(self.parse_scalars_map()?),
                        "counters" => counters = Some(self.parse_counters_map()?),
                        "tags" => tags = Some(self.parse_string_set()?),
                        "events" => events = Some(self.parse_string_vec()?),
                        other => return Err(format!("unknown OracleFrame field '{other}'")),
                    }
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => break,
                        other => {
                            return Err(format!(
                                "expected ',' or '}}' in OracleFrame at byte {}, got {:?}",
                                self.pos,
                                other.map(|b| b as char)
                            ));
                        }
                    }
                }
            }
            self.expect_byte(b'}')?;

            Ok(OracleFrame {
                tick: tick.ok_or("missing OracleFrame field 'tick'")?,
                state_digest: state_digest.ok_or("missing OracleFrame field 'state_digest'")?,
                scalars: scalars.ok_or("missing OracleFrame field 'scalars'")?,
                counters: counters.ok_or("missing OracleFrame field 'counters'")?,
                tags: tags.ok_or("missing OracleFrame field 'tags'")?,
                events: events.ok_or("missing OracleFrame field 'events'")?,
            })
        }

        fn parse_frames(&mut self) -> Result<Vec<OracleFrame>, String> {
            self.expect_byte(b'[')?;
            let mut frames = Vec::new();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(frames);
            }
            loop {
                frames.push(self.parse_frame()?);
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b']') => {
                        self.pos += 1;
                        return Ok(frames);
                    }
                    other => {
                        return Err(format!(
                            "expected ',' or ']' in frames array at byte {}, got {:?}",
                            self.pos,
                            other.map(|b| b as char)
                        ));
                    }
                }
            }
        }

        fn parse_trace(&mut self) -> Result<OracleTrace, String> {
            self.expect_byte(b'{')?;
            let mut schema_version: Option<u32> = None;
            let mut sheet_id: Option<String> = None;
            let mut hz: Option<u32> = None;
            let mut seed: Option<u64> = None;
            let mut frames: Option<Vec<OracleFrame>> = None;

            if self.peek() != Some(b'}') {
                loop {
                    let key = self.parse_string_cow()?;
                    self.expect_byte(b':')?;
                    match key.as_ref() {
                        "schema_version" => schema_version = Some(self.parse_u32()?),
                        "sheet_id" => sheet_id = Some(self.parse_string()?),
                        "hz" => hz = Some(self.parse_u32()?),
                        "seed" => seed = Some(self.parse_u64()?),
                        "frames" => frames = Some(self.parse_frames()?),
                        other => return Err(format!("unknown OracleTrace field '{other}'")),
                    }
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => break,
                        other => {
                            return Err(format!(
                                "expected ',' or '}}' in OracleTrace at byte {}, got {:?}",
                                self.pos,
                                other.map(|b| b as char)
                            ));
                        }
                    }
                }
            }
            self.expect_byte(b'}')?;
            self.skip_ws();
            if self.pos != self.bytes.len() {
                return Err(format!(
                    "trailing characters after OracleTrace JSON at byte {}",
                    self.pos
                ));
            }

            Ok(OracleTrace {
                schema_version: schema_version
                    .ok_or("missing OracleTrace field 'schema_version'")?,
                sheet_id: sheet_id.ok_or("missing OracleTrace field 'sheet_id'")?,
                hz: hz.ok_or("missing OracleTrace field 'hz'")?,
                seed: seed.ok_or("missing OracleTrace field 'seed'")?,
                frames: frames.ok_or("missing OracleTrace field 'frames'")?,
            })
        }
    }

    pub(super) fn parse_oracle_trace(src: &str) -> Result<OracleTrace, String> {
        Parser::new(src).parse_trace()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_trace(seed: u64) -> OracleTrace {
        let mut trace = OracleTrace::new("sheet_unit_test", 120, seed);
        for tick in 0..5_u64 {
            let mut frame = OracleFrame::new(tick, 0x1000 + tick * 17 + seed)
                .with_scalar("pos_x", (tick as f64) * 0.25)
                .with_scalar("zero_signed", if tick == 0 { -0.0 } else { 0.0 })
                .with_counter("steps", tick as i64)
                .with_tag("grounded");
            if tick == 2 {
                frame = frame.with_tag("ads").with_event("shot_fired");
            }
            trace.push_frame(frame);
        }
        trace
    }

    #[test]
    fn finite_rejection_catches_nan_and_infinities() {
        let nan_frame = OracleFrame::new(3, 42).with_scalar("aim", f64::NAN);
        let err = nan_frame.assert_all_finite().unwrap_err();
        assert!(err.contains("tick 3"));
        assert!(err.contains("aim"));

        let inf_frame = OracleFrame::new(4, 42).with_scalar("speed", f64::INFINITY);
        assert!(inf_frame.assert_all_finite().is_err());

        let neg_inf_trace = OracleTrace::new("sheet_inf", 120, 1)
            .with_frame(OracleFrame::new(0, 1).with_scalar("vel", f64::NEG_INFINITY));
        assert!(neg_inf_trace.assert_all_finite().is_err());
        assert!(neg_inf_trace.to_json_canonical().is_err());

        // diff_traces also rejects non-finite scalars even if expected == actual (both INF).
        let report = diff_traces(&neg_inf_trace, &neg_inf_trace, OracleTolerance::default());
        assert!(!report.passed);
        assert_eq!(
            report.first_divergence.as_ref().map(|d| d.field_path.as_str()),
            Some("scalars.vel")
        );
    }

    #[test]
    fn exact_self_diff_and_negative_zero_canonicalization() {
        let mut trace_a = sample_trace(7);
        let mut trace_b = sample_trace(7);
        trace_a.frames[0].scalars.insert("zero_signed".to_string(), -0.0);
        trace_b.frames[0].scalars.insert("zero_signed".to_string(), 0.0);

        assert_eq!(trace_a.trace_digest(), trace_b.trace_digest());
        let report = diff_traces(&trace_a, &trace_b, OracleTolerance::EXACT);
        assert!(report.passed);
        assert_eq!(report.matched_frames, 5);
        assert_eq!(report.total_frames, 5);
        assert_eq!(report.max_scalar_delta, 0.0);
        assert!(report.first_divergence.is_none());
    }

    #[test]
    fn first_divergent_tick_pinpoints_mutated_scalar_counter_tag_and_event() {
        let baseline = sample_trace(11);

        // Mutated scalar beyond tolerance.
        let mut bad_scalar = baseline.clone();
        bad_scalar.frames[3].scalars.insert("pos_x".to_string(), 9.99);
        let rep = diff_traces(&baseline, &bad_scalar, OracleTolerance::default());
        assert!(!rep.passed);
        assert_eq!(rep.matched_frames, 4);
        let div = rep.first_divergence.expect("expected scalar divergence");
        assert_eq!(div.tick, 3);
        assert_eq!(div.field_path, "scalars.pos_x");

        // Mutated counter.
        let mut bad_counter = baseline.clone();
        bad_counter.frames[1].counters.insert("steps".to_string(), 99);
        let rep = diff_traces(&baseline, &bad_counter, OracleTolerance::default());
        assert!(!rep.passed);
        let div = rep.first_divergence.expect("expected counter divergence");
        assert_eq!(div.tick, 1);
        assert_eq!(div.field_path, "counters.steps");

        // Mutated tag.
        let mut bad_tag = baseline.clone();
        bad_tag.frames[2].tags.remove("ads");
        let rep = diff_traces(&baseline, &bad_tag, OracleTolerance::default());
        assert!(!rep.passed);
        let div = rep.first_divergence.expect("expected tag divergence");
        assert_eq!(div.tick, 2);
        assert_eq!(div.field_path, "tags.ads");

        // Mutated event.
        let mut bad_event = baseline.clone();
        bad_event.frames[2].events[0] = "reloaded".to_string();
        let rep = diff_traces(&baseline, &bad_event, OracleTolerance::default());
        assert!(!rep.passed);
        let div = rep.first_divergence.expect("expected event divergence");
        assert_eq!(div.tick, 2);
        assert_eq!(div.field_path, "events[0]");
    }

    #[test]
    fn canonical_json_round_trip_preserves_digest_and_eliminates_negative_zero() {
        let mut trace = sample_trace(99);
        trace.frames[0]
            .scalars
            .insert("f32_promoted_dt".to_string(), f64::from(1.0_f32 / 120.0_f32));
        trace.frames[0]
            .scalars
            .insert("f32_promoted_offset".to_string(), f64::from(-0.14000002_f32));
        let json = trace.to_json_canonical().expect("canonical json");
        assert!(!json.contains("-0.0"), "negative zero must be canonicalized");
        let decoded = OracleTrace::from_json(&json).expect("decode json");
        assert_eq!(trace.trace_digest(), decoded.trace_digest());
        let report = diff_traces(&trace, &decoded, OracleTolerance::EXACT);
        assert!(report.passed);
    }

    #[test]
    fn verify_sheet_determinism_and_finiteness_passes_for_clean_harness() {
        struct CleanHarness;
        impl SpecSheetHarness for CleanHarness {
            fn sheet_id(&self) -> &'static str {
                "sheet_unit_test"
            }
            fn run_trace(&self, seed: u64) -> OracleTrace {
                sample_trace(seed)
            }
        }

        let trace = verify_sheet_determinism_and_finiteness(&CleanHarness, 1234)
            .expect("deterministic finite harness must pass");
        assert_eq!(trace.frames.len(), 5);
    }

    #[test]
    fn sorted_merge_missing_extra_keys_and_byte_exact_canonical_json() {
        let mut exp = OracleTrace::new("sheet_merge", 60, 1).with_frame(
            OracleFrame::new(0, 7)
                .with_scalar("a", -0.0)
                .with_scalar("b", 2.0)
                .with_scalar("d", 4.0)
                .with_counter("c1", 10)
                .with_counter("c3", 30)
                .with_tag("grounded"),
        );
        let mut expected_canon = exp.clone();
        expected_canon.frames[0].scalars.insert("a".to_string(), 0.0);
        let expected_json = serde_json::to_string(&expected_canon).expect("serde ref");
        assert_eq!(
            exp.to_json_canonical().expect("canon"),
            expected_json,
            "borrowed serializer must match serde_json::to_string byte-for-byte"
        );

        let mut act = exp.clone();
        act.frames[0].scalars.remove("b");
        let rep = diff_traces(&exp, &act, OracleTolerance::EXACT);
        assert!(!rep.passed);
        let d = rep.first_divergence.expect("missing scalar");
        assert_eq!(d.field_path, "scalars.b");
        assert_eq!(d.actual, "<missing>");

        let mut act_extra = exp.clone();
        act_extra.frames[0].scalars.insert("c".to_string(), 3.0);
        let rep = diff_traces(&exp, &act_extra, OracleTolerance::EXACT);
        let d = rep.first_divergence.expect("extra scalar");
        assert_eq!(d.field_path, "scalars.c");
        assert_eq!(d.expected, "<missing>");

        let mut act_ctr = exp.clone();
        act_ctr.frames[0].counters.insert("c2".to_string(), 20);
        let rep = diff_traces(&exp, &act_ctr, OracleTolerance::EXACT);
        let d = rep.first_divergence.expect("extra counter");
        assert_eq!(d.field_path, "counters.c2");
        assert_eq!(d.expected, "<missing>");

        // Escaped field key path exercises Cow::Owned branch cleanly.
        exp.frames[0].scalars.insert("a".to_string(), 0.0);
        let escaped = expected_json.replace("\"tick\"", "\"\\u0074ick\"");
        let decoded = OracleTrace::from_json(&escaped).expect("escaped key decode");
        assert_eq!(decoded, exp);
    }
}
