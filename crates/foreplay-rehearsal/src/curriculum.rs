// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Physics-gated auto-curriculum builder and Ajian BVH manifest ingestion.

#![forbid(unsafe_code)]

use crate::learn::{Pair, pairs};
use bevy_math::{Quat, Vec3};
use foreplay_motion::clip_audit::{
    AuditConfig, AuditFrame, AuditIssueKind, ClipPhysicsReport, audit_bvh_clip,
    detect_bvh_audit_mapping,
};
use foreplay_motion::ik::two_bone;
use foreplay_motion::instinct::{JOINTS, TIPS};
use foreplay_motion::pose_reconstruct::{ReconstructConfig, SparseKeyPose, reconstruct_motion};
use foreplay_motion::skeleton::{Clip, Globals, Leg, Skeleton};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

const CONTACT_HEIGHT_MARGIN_M: f32 = 0.05;
const CONTACT_MAX_VERT_SPEED_MPS: f32 = 0.25;
const CONTACT_MIN_TOTAL_SPEED_MPS: f32 = 0.45;
const REPAIRED_QUALITY_FACTOR: f32 = 0.85;
const MAX_REPAIR_KEYS: usize = 2048;

const BLOCKED_MANIFEST_TOKENS: &[&str] = &["ac02", "ajian-character", "start.html"];

const NON_COMMERCIAL_SUBSTRINGS: &[&str] = &[
    "non-commercial",
    "noncommercial",
    "no commercial",
    "no-commercial",
    "cc-by-nc",
    "cc by-nc",
    "cc_by_nc",
    "cc-by-sa",
    "cc by-sa",
    "cc_by_sa",
    "cc-by-nd",
    "cc by-nd",
    "cc_by_nd",
    "gpl",
    "agpl",
    "proprietary",
    "all rights reserved",
    "research-only",
    "research only",
    "academic only",
    "academic-only",
    "educational only",
    "personal use only",
];

fn sanitize_finite(val: f32, fallback: f32) -> f32 {
    if val.is_finite() { val } else { fallback }
}

fn sanitize_non_negative(val: f32, fallback: f32) -> f32 {
    if val.is_finite() && val >= 0.0 {
        val
    } else {
        fallback
    }
}

fn sanitize_positive(val: f32, fallback: f32) -> f32 {
    if val.is_finite() && val > 0.0 {
        val
    } else {
        fallback
    }
}

/// Configuration thresholds and weighting bounds for [`CurriculumBuilder`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CurriculumConfig {
    /// Height of the supporting floor plane in metres (+Y up).
    pub floor_y: f32,
    /// Maximum allowed penetration below `floor_y` in metres.
    pub max_penetration_m: f32,
    /// Maximum allowed horizontal foot speed while planted, in m/s.
    pub max_foot_skate_mps: f32,
    /// Maximum allowed airborne vertical acceleration residual from `-gravity`, in m/s².
    pub max_gravity_residual_mps2: f32,
    /// Whether salvageable physics issues should be auto-repaired and re-audited.
    pub attempt_auto_repair: bool,
    /// Maximum pose samples extracted per clip (before mirror doubling in `learn::pairs`).
    pub max_pairs_per_clip: usize,
    /// Lower bound for assigned per-clip quality weights.
    pub min_weight: f32,
    /// Upper bound for assigned per-clip quality weights.
    pub max_weight: f32,
}

impl Default for CurriculumConfig {
    fn default() -> Self {
        Self {
            floor_y: 0.0,
            max_penetration_m: 0.01,
            max_foot_skate_mps: 0.15,
            max_gravity_residual_mps2: 1.5,
            attempt_auto_repair: true,
            max_pairs_per_clip: 64,
            min_weight: 0.25,
            max_weight: 2.0,
        }
    }
}

impl CurriculumConfig {
    fn sanitized(&self) -> Self {
        let def = Self::default();
        let min_weight = sanitize_non_negative(self.min_weight, def.min_weight);
        let raw_max = sanitize_non_negative(self.max_weight, def.max_weight);
        let max_weight = raw_max.max(min_weight);
        Self {
            floor_y: sanitize_finite(self.floor_y, def.floor_y),
            max_penetration_m: sanitize_non_negative(self.max_penetration_m, def.max_penetration_m),
            max_foot_skate_mps: sanitize_non_negative(
                self.max_foot_skate_mps,
                def.max_foot_skate_mps,
            ),
            max_gravity_residual_mps2: sanitize_non_negative(
                self.max_gravity_residual_mps2,
                def.max_gravity_residual_mps2,
            ),
            attempt_auto_repair: self.attempt_auto_repair,
            max_pairs_per_clip: self.max_pairs_per_clip,
            min_weight,
            max_weight,
        }
    }

    fn audit_config(&self) -> AuditConfig {
        AuditConfig {
            floor_y: self.floor_y,
            max_penetration_m: self.max_penetration_m,
            max_foot_skate_mps: self.max_foot_skate_mps,
            max_gravity_residual_mps2: self.max_gravity_residual_mps2,
            ..AuditConfig::default()
        }
    }
}

/// Gate outcome assigned to an audited clip.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ClipVerdict {
    Accepted,
    RepairedAndAccepted,
    Rejected,
}

/// Per-clip audit record stored inside [`CurriculumReport`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AuditedClipRecord {
    pub name: String,
    pub verdict: ClipVerdict,
    pub reason: String,
    pub frame_count: usize,
    pub duration_s: f32,
    pub initial_max_skate_mps: f32,
    pub initial_max_penetration_m: f32,
    pub final_max_skate_mps: f32,
    pub final_max_penetration_m: f32,
    pub quality_weight: f32,
    pub difficulty: f32,
    pub emitted_pairs: usize,
}

/// Training pair annotated with physics-quality weight, difficulty, and clip origin.
pub struct WeightedPair {
    pub pair: Pair,
    pub weight: f32,
    pub difficulty: f32,
    pub source_clip: String,
}

impl Clone for WeightedPair {
    fn clone(&self) -> Self {
        Self {
            pair: Pair {
                x: self.pair.x,
                y: self.pair.y,
            },
            weight: self.weight,
            difficulty: self.difficulty,
            source_clip: self.source_clip.clone(),
        }
    }
}

fn deserialize_featured<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: Deserializer<'de>,
{
    let val = Value::deserialize(deserializer)?;
    let truthy = match val {
        Value::Bool(b) => b,
        Value::Number(n) => n.as_i64().is_some_and(|i| i != 0) || n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => {
            let trimmed = s.trim().to_ascii_lowercase();
            !trimmed.is_empty() && !matches!(trimmed.as_str(), "0" | "false" | "no" | "none")
        }
        _ => false,
    };
    Ok(truthy)
}

/// Entry parsed from manifests emitted by `scripts/instinct/fetch_ajian_motions.py`.
///
/// Supports both the `--emit-audit-manifest` schema (`foreplay.instinct.audit_manifest.v1`)
/// and the `--manifest-only` catalog schema.
///
/// License policy: omitted `license` (`None`) and omitted `commercial_ok` (`None`) are
/// allowed so existing MIT `foreplay.instinct.audit_manifest.v1` manifests (which omit
/// per-entry license metadata) continue to load cleanly. Any explicit `commercial_ok: false`
/// or denied license marker (non-commercial, copyleft, proprietary, etc.) is hard-blocked.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AjianManifestEntry {
    #[serde(default)]
    pub id: String,
    #[serde(default, alias = "filename", alias = "file")]
    pub bvh_path: String,
    #[serde(default)]
    pub bvh: String,
    #[serde(default)]
    pub json: String,
    #[serde(default)]
    pub same_body_as: String,
    #[serde(default)]
    pub local_bvh_path: Option<String>,
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub sha256_bvh: String,
    #[serde(default)]
    pub sha256_json: String,
    #[serde(default)]
    pub en: String,
    #[serde(default)]
    pub zh: String,
    #[serde(default)]
    pub ja: String,
    #[serde(default)]
    pub frames: usize,
    #[serde(default)]
    pub seconds: f32,
    #[serde(default, deserialize_with = "deserialize_featured")]
    pub featured: bool,
    #[serde(default)]
    pub is_featured: Option<bool>,
    #[serde(default)]
    pub license: Option<String>,
    #[serde(default)]
    pub commercial_ok: Option<bool>,
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_decode_once(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn percent_decode_twice(s: &str) -> String {
    let first = percent_decode_once(s);
    if first == s {
        return first;
    }
    percent_decode_once(&first)
}

fn collapse_separators(s: &str) -> String {
    s.chars()
        .filter(|c| !matches!(c, '_' | '-' | '.' | ' '))
        .collect::<String>()
        .to_ascii_lowercase()
}

fn find_blocked_token(s: &str) -> Option<&'static str> {
    let decoded = percent_decode_twice(s);
    let lower = decoded.to_ascii_lowercase();
    if let Some(tok) = BLOCKED_MANIFEST_TOKENS
        .iter()
        .copied()
        .find(|tok| lower.contains(tok))
    {
        return Some(tok);
    }
    let compact = collapse_separators(&lower);
    if compact.contains("ac02") {
        return Some("ac02");
    }
    if compact.contains("ajiancharacter") {
        return Some("ajian-character");
    }
    if compact.contains("starthtml") {
        return Some("start.html");
    }
    None
}

fn is_windows_drive_path(s: &str) -> bool {
    let bytes = s.as_bytes();
    bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && matches!(bytes[2], b'/' | b'\\')
}

fn is_absolute_path(s: &str) -> bool {
    s.starts_with('/') || s.starts_with('\\') || is_windows_drive_path(s)
}

fn has_unsafe_path_value(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    let decoded = percent_decode_twice(s);
    for candidate in [s, decoded.as_str()] {
        if candidate.contains('\0') || is_absolute_path(candidate) {
            return true;
        }
        let norm = candidate.replace('\\', "/");
        if norm.split('/').any(|seg| seg == "..") || find_blocked_token(candidate).is_some() {
            return true;
        }
    }
    false
}

fn has_non_commercial_license_marker(license: &str) -> bool {
    let lower = license.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    if NON_COMMERCIAL_SUBSTRINGS
        .iter()
        .any(|pat| lower.contains(pat))
    {
        return true;
    }
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| matches!(tok, "nc" | "academic" | "noncommercial" | "restricted"))
}

impl AjianManifestEntry {
    /// Returns `true` only when the entry passes ID, path, license, and `AC02` firewalls.
    ///
    /// Omitted `license` (`None`) and `commercial_ok` (`None`) are permitted for
    /// compatibility with `foreplay.instinct.audit_manifest.v1` MIT manifests; any explicit
    /// `commercial_ok: false` or denied license string is rejected.
    pub fn is_commercial_safe(&self) -> bool {
        let id = self.id.trim();
        if id.is_empty() || id.contains('\0') || find_blocked_token(id).is_some() {
            return false;
        }
        if self.commercial_ok == Some(false) {
            return false;
        }
        if let Some(license) = self.license.as_deref()
            && has_non_commercial_license_marker(license)
        {
            return false;
        }
        let paths = [
            self.bvh_path.as_str(),
            self.bvh.as_str(),
            self.json.as_str(),
            self.same_body_as.as_str(),
            self.local_bvh_path.as_deref().unwrap_or(""),
            self.url.as_deref().unwrap_or(""),
        ];
        if paths.iter().any(|p| has_unsafe_path_value(p)) {
            return false;
        }
        true
    }
}

fn value_contains_ac02(val: &Value) -> bool {
    match val {
        Value::String(s) => {
            let decoded = percent_decode_twice(s).to_ascii_lowercase();
            decoded.contains("ac02") || collapse_separators(&decoded).contains("ac02")
        }
        Value::Array(items) => items.iter().any(value_contains_ac02),
        Value::Object(map) => map.values().any(value_contains_ac02),
        _ => false,
    }
}

fn value_contains_blocked_token(val: &Value) -> Option<&'static str> {
    match val {
        Value::String(s) => find_blocked_token(s),
        Value::Array(items) => items.iter().find_map(value_contains_blocked_token),
        Value::Object(map) => map.values().find_map(value_contains_blocked_token),
        _ => None,
    }
}

/// Parses an Ajian motion manifest JSON string (top-level array or object with
/// `"motions"`, `"entries"`, or `"clips"`). Hard-blocks any `AC02`, path-traversal,
/// absolute-path, or non-commercial/copyleft entry by returning `Err(...)` instead
/// of silently skipping it.
///
/// Omitted `license` and `commercial_ok` fields are allowed so existing
/// `foreplay.instinct.audit_manifest.v1` MIT manifests continue to parse; explicit
/// `commercial_ok: false` or denied license values are always rejected.
pub fn parse_ajian_manifest_json(json: &str) -> Result<Vec<AjianManifestEntry>, String> {
    let root: Value =
        serde_json::from_str(json).map_err(|e| format!("invalid Ajian manifest JSON: {e}"))?;

    let items: &[Value] = match &root {
        Value::Array(arr) => arr.as_slice(),
        Value::Object(obj) => {
            if let Some(Value::Array(arr)) = obj.get("entries") {
                arr.as_slice()
            } else if let Some(Value::Array(arr)) = obj.get("motions") {
                arr.as_slice()
            } else if let Some(Value::Array(arr)) = obj.get("clips") {
                arr.as_slice()
            } else {
                return Err(
                    "Ajian manifest JSON must be an array or contain an 'entries', 'motions', or 'clips' array"
                        .to_string(),
                );
            }
        }
        _ => {
            return Err(
                "Ajian manifest JSON must be an array or object containing an entry array"
                    .to_string(),
            );
        }
    };

    let mut entries = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        if let Some(tok) = value_contains_blocked_token(item) {
            let label = item
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("<unknown>");
            if tok == "ac02" || value_contains_ac02(item) {
                return Err(format!(
                    "blocked AC02 non-commercial asset at entry {idx} ('{label}')"
                ));
            }
            return Err(format!(
                "blocked asset token '{tok}' at entry {idx} ('{label}')"
            ));
        }

        let entry: AjianManifestEntry = serde_json::from_value(item.clone())
            .map_err(|e| format!("invalid Ajian manifest entry at index {idx}: {e}"))?;

        if !entry.is_commercial_safe() {
            let id = entry.id.trim();
            if id.to_ascii_lowercase().contains("ac02") || value_contains_ac02(item) {
                return Err(format!(
                    "blocked AC02 non-commercial asset at entry {idx} ('{id}')"
                ));
            }
            return Err(format!(
                "blocked non-commercial or unsafe asset at entry {idx} ('{id}')"
            ));
        }

        entries.push(entry);
    }

    Ok(entries)
}

/// Summary report produced by [`CurriculumBuilder::finalize`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CurriculumReport {
    pub total_clips: usize,
    pub accepted: usize,
    pub repaired_and_accepted: usize,
    pub rejected: usize,
    pub total_pairs: usize,
    pub records: Vec<AuditedClipRecord>,
}

impl CurriculumReport {
    /// Serializes this report as pretty-printed JSON.
    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self)
            .map_err(|e| format!("failed to serialize CurriculumReport: {e}"))
    }
}

/// Physics-gated curriculum builder that audits clips, optionally repairs
/// salvageable defects, weights pairs by physics quality, and orders them
/// strictly easy to hard.
pub struct CurriculumBuilder {
    config: CurriculumConfig,
    pairs: Vec<WeightedPair>,
    records: Vec<AuditedClipRecord>,
    accepted: usize,
    repaired_and_accepted: usize,
    rejected: usize,
}

impl Default for CurriculumBuilder {
    fn default() -> Self {
        Self::new(CurriculumConfig::default())
    }
}

impl CurriculumBuilder {
    /// Creates a new builder using sanitized thresholds from `config`.
    pub fn new(config: CurriculumConfig) -> Self {
        Self {
            config: config.sanitized(),
            pairs: Vec::new(),
            records: Vec::new(),
            accepted: 0,
            repaired_and_accepted: 0,
            rejected: 0,
        }
    }

    /// Audits a single clip, optionally attempts reconstruction-based repair for
    /// salvageable physics defects, extracts weighted training pairs if accepted,
    /// and returns the clip's [`AuditedClipRecord`].
    pub fn ingest_clip(&mut self, name: &str, sk: &Skeleton, clip: &Clip) -> AuditedClipRecord {
        let clip_name = name.to_string();
        if clip.is_empty() {
            return self.push_rejected(clip_name, "empty clip", 0, 0.0, 0.0, 0.0, 0.0, 0.0);
        }

        if !clip.fps.is_finite() || clip.fps <= 0.0 {
            return self.push_rejected(
                clip_name,
                format!("invalid clip fps {}", clip.fps),
                clip.len(),
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            );
        }

        if clip.root.len() != clip.rot.len() {
            return self.push_rejected(
                clip_name,
                format!(
                    "root length ({}) does not match rot length ({})",
                    clip.root.len(),
                    clip.rot.len()
                ),
                clip.len(),
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            );
        }

        if clip_has_non_finite_values(clip) {
            return self.push_rejected(
                clip_name,
                "clip contains non-finite root or joint rotation values",
                clip.len(),
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            );
        }

        let audit_cfg = self.config.audit_config();
        let initial_report = match audit_bvh_clip(sk, clip, &audit_cfg) {
            Ok(report) => report,
            Err(err) => {
                return self.push_rejected(clip_name, err, clip.len(), 0.0, 0.0, 0.0, 0.0, 0.0);
            }
        };

        let init_skate = sanitize_non_negative(initial_report.max_foot_skate_mps, 0.0);
        let init_pen = sanitize_non_negative(initial_report.max_penetration_m, 0.0);
        let duration_s = sanitize_non_negative(initial_report.duration_s, 0.0);

        if has_hard_reject_issue(&initial_report) {
            return self.push_rejected(
                clip_name,
                format!(
                    "hard physics reject: {}",
                    summarize_issues(&initial_report)
                ),
                initial_report.frame_count,
                duration_s,
                init_skate,
                init_pen,
                init_skate,
                init_pen,
            );
        }

        let mut extracted_frames = extract_audit_frames(sk, clip, &audit_cfg).ok();
        let (verdict, reason, final_report, clean_clip) = if initial_report.passed {
            (
                ClipVerdict::Accepted,
                "passed physics audit".to_string(),
                initial_report,
                clip.clone(),
            )
        } else if self.config.attempt_auto_repair && only_salvageable_issues(&initial_report) {
            let repair_outcome = extracted_frames
                .as_deref()
                .ok_or_else(|| "could not extract FK frames for repair".to_string())
                .and_then(|frames| attempt_repair(sk, frames, clip, &self.config, &audit_cfg));

            match repair_outcome {
                Ok((repaired_frames, repaired_report, repaired_clip)) => {
                    let final_skate = sanitize_non_negative(repaired_report.max_foot_skate_mps, 0.0);
                    let final_pen = sanitize_non_negative(repaired_report.max_penetration_m, 0.0);
                    if repaired_report.passed && !has_hard_reject_issue(&repaired_report) {
                        extracted_frames = Some(repaired_frames);
                        (
                            ClipVerdict::RepairedAndAccepted,
                            format!(
                                "auto-repaired salvageable issues: {}",
                                summarize_issues(&initial_report)
                            ),
                            repaired_report,
                            repaired_clip,
                        )
                    } else {
                        return self.push_rejected(
                            clip_name,
                            format!(
                                "auto-repair failed re-audit: {}",
                                summarize_issues(&repaired_report)
                            ),
                            initial_report.frame_count,
                            duration_s,
                            init_skate,
                            init_pen,
                            final_skate,
                            final_pen,
                        );
                    }
                }
                Err(err) => {
                    return self.push_rejected(
                        clip_name,
                        format!("auto-repair error: {err}"),
                        initial_report.frame_count,
                        duration_s,
                        init_skate,
                        init_pen,
                        init_skate,
                        init_pen,
                    );
                }
            }
        } else {
            return self.push_rejected(
                clip_name,
                format!("failed physics audit: {}", summarize_issues(&initial_report)),
                initial_report.frame_count,
                duration_s,
                init_skate,
                init_pen,
                init_skate,
                init_pen,
            );
        };

        let final_skate = sanitize_non_negative(final_report.max_foot_skate_mps, 0.0);
        let final_pen = sanitize_non_negative(final_report.max_penetration_m, 0.0);
        let final_grav = sanitize_non_negative(final_report.gravity_rmse_mps2, 0.0);

        let quality_weight =
            compute_quality_weight(final_skate, final_pen, final_grav, verdict, &self.config);
        let difficulty = extracted_frames
            .as_deref()
            .map_or(0.0, compute_difficulty);

        let mut emitted_pairs = 0usize;
        let mut final_reason = reason;
        if self.config.max_pairs_per_clip > 0 && skeleton_supports_instinct_pairs(sk) {
            let raw_pairs = pairs(sk, &clean_clip, self.config.max_pairs_per_clip);
            emitted_pairs = raw_pairs.len();
            self.pairs.reserve(emitted_pairs);
            for pair in raw_pairs {
                self.pairs.push(WeightedPair {
                    pair,
                    weight: quality_weight,
                    difficulty,
                    source_clip: clip_name.clone(),
                });
            }
        } else if self.config.max_pairs_per_clip > 0 {
            final_reason.push_str(" (skeleton missing Instinct joints/tips; 0 pairs emitted)");
        }

        match verdict {
            ClipVerdict::Accepted => self.accepted += 1,
            ClipVerdict::RepairedAndAccepted => self.repaired_and_accepted += 1,
            ClipVerdict::Rejected => self.rejected += 1,
        }

        let record = AuditedClipRecord {
            name: clip_name,
            verdict,
            reason: final_reason,
            frame_count: final_report.frame_count,
            duration_s: sanitize_non_negative(final_report.duration_s, duration_s),
            initial_max_skate_mps: init_skate,
            initial_max_penetration_m: init_pen,
            final_max_skate_mps: final_skate,
            final_max_penetration_m: final_pen,
            quality_weight,
            difficulty,
            emitted_pairs,
        };
        self.records.push(record.clone());
        record
    }

    /// Consumes the builder, sorts all collected pairs easy-to-hard (with a
    /// deterministic tie-break by `source_clip`), and returns the pairs and report.
    pub fn finalize(mut self) -> (Vec<WeightedPair>, CurriculumReport) {
        self.pairs.sort_by(|a, b| {
            a.difficulty
                .total_cmp(&b.difficulty)
                .then_with(|| a.source_clip.cmp(&b.source_clip))
        });

        let report = CurriculumReport {
            total_clips: self.records.len(),
            accepted: self.accepted,
            repaired_and_accepted: self.repaired_and_accepted,
            rejected: self.rejected,
            total_pairs: self.pairs.len(),
            records: self.records,
        };
        (self.pairs, report)
    }

    #[allow(clippy::too_many_arguments)]
    fn push_rejected(
        &mut self,
        name: String,
        reason: impl Into<String>,
        frame_count: usize,
        duration_s: f32,
        initial_max_skate_mps: f32,
        initial_max_penetration_m: f32,
        final_max_skate_mps: f32,
        final_max_penetration_m: f32,
    ) -> AuditedClipRecord {
        self.rejected += 1;
        let record = AuditedClipRecord {
            name,
            verdict: ClipVerdict::Rejected,
            reason: reason.into(),
            frame_count,
            duration_s: sanitize_non_negative(duration_s, 0.0),
            initial_max_skate_mps: sanitize_non_negative(initial_max_skate_mps, 0.0),
            initial_max_penetration_m: sanitize_non_negative(initial_max_penetration_m, 0.0),
            final_max_skate_mps: sanitize_non_negative(final_max_skate_mps, 0.0),
            final_max_penetration_m: sanitize_non_negative(final_max_penetration_m, 0.0),
            quality_weight: 0.0,
            difficulty: 0.0,
            emitted_pairs: 0,
        };
        self.records.push(record.clone());
        record
    }
}

fn clip_has_non_finite_values(clip: &Clip) -> bool {
    if clip.root.iter().any(|p| !p.is_finite()) {
        return true;
    }
    clip.rot
        .iter()
        .any(|frame| frame.iter().any(|q| !q.is_finite() || q.length_squared() <= 1e-12))
}

fn skeleton_supports_instinct_pairs(sk: &Skeleton) -> bool {
    JOINTS.iter().all(|n| sk.find(&[n]).is_some()) && TIPS.iter().all(|n| sk.find(&[n]).is_some())
}

fn has_hard_reject_issue(report: &ClipPhysicsReport) -> bool {
    report.issues.iter().any(|issue| {
        matches!(
            issue.kind,
            AuditIssueKind::NonFinite | AuditIssueKind::NonMonotonicTime
        )
    })
}

fn only_salvageable_issues(report: &ClipPhysicsReport) -> bool {
    !report.issues.is_empty()
        && report.issues.iter().all(|issue| {
            matches!(
                issue.kind,
                AuditIssueKind::FootSkate
                    | AuditIssueKind::FloorPenetration
                    | AuditIssueKind::GravityResidual
            )
        })
}

fn summarize_issues(report: &ClipPhysicsReport) -> String {
    let mut skate = 0usize;
    let mut pen = 0usize;
    let mut grav = 0usize;
    let mut flip = 0usize;
    let mut non_finite = 0usize;
    let mut non_mono = 0usize;
    for issue in &report.issues {
        match issue.kind {
            AuditIssueKind::FootSkate => skate += 1,
            AuditIssueKind::FloorPenetration => pen += 1,
            AuditIssueKind::GravityResidual => grav += 1,
            AuditIssueKind::JointFlip => flip += 1,
            AuditIssueKind::NonFinite => non_finite += 1,
            AuditIssueKind::NonMonotonicTime => non_mono += 1,
        }
    }
    let mut parts = Vec::new();
    if non_finite > 0 {
        parts.push(format!("NonFinite({non_finite})"));
    }
    if non_mono > 0 {
        parts.push(format!("NonMonotonicTime({non_mono})"));
    }
    if flip > 0 {
        parts.push(format!("JointFlip({flip})"));
    }
    if pen > 0 {
        parts.push(format!("FloorPenetration({pen})"));
    }
    if skate > 0 {
        parts.push(format!("FootSkate({skate})"));
    }
    if grav > 0 {
        parts.push(format!("GravityResidual({grav})"));
    }
    if parts.is_empty() {
        "none".to_string()
    } else {
        parts.join(", ")
    }
}

fn finite_difference_velocity(positions: &[Vec3], index: usize, dt: f32) -> Option<Vec3> {
    let curr = *positions.get(index)?;
    if !curr.is_finite() {
        return None;
    }
    if positions.len() < 2 || !dt.is_finite() || dt <= 0.0 {
        return Some(Vec3::ZERO);
    }
    let (delta, span) = if index == 0 {
        (positions[1] - curr, dt)
    } else if index + 1 == positions.len() {
        (curr - positions[index - 1], dt)
    } else {
        (positions[index + 1] - positions[index - 1], 2.0 * dt)
    };
    if delta.is_finite() {
        Some(delta / span)
    } else {
        None
    }
}

fn infer_foot_contact(positions: &[Vec3], index: usize, dt: f32, cfg: &AuditConfig) -> bool {
    let Some(pos) = positions.get(index).copied() else {
        return false;
    };
    if !pos.is_finite() || !cfg.floor_y.is_finite() {
        return false;
    }
    if pos.y > cfg.floor_y + CONTACT_HEIGHT_MARGIN_M {
        return false;
    }
    let Some(vel) = finite_difference_velocity(positions, index, dt) else {
        return false;
    };
    let max_total = (cfg.max_foot_skate_mps * 2.5).max(CONTACT_MIN_TOTAL_SPEED_MPS);
    vel.y.abs() <= CONTACT_MAX_VERT_SPEED_MPS && vel.length() <= max_total
}

fn extract_audit_frames(
    sk: &Skeleton,
    clip: &Clip,
    audit_cfg: &AuditConfig,
) -> Result<Vec<AuditFrame>, String> {
    let mapping = detect_bvh_audit_mapping(sk)
        .ok_or_else(|| "could not detect root/foot joints in skeleton".to_string())?;
    let frame_count = clip.len();
    let mut globals = Globals::default();
    let mut root_positions = Vec::with_capacity(frame_count);
    let mut left_foot_positions = Vec::with_capacity(frame_count);
    let mut right_foot_positions = Vec::with_capacity(frame_count);
    let mut head_rotations = Vec::with_capacity(frame_count);

    for (root_pos, local_rot) in clip.root.iter().zip(clip.rot.iter()) {
        if local_rot.len() != sk.len() {
            return Err("frame joint rotation count does not match skeleton".to_string());
        }
        sk.fk(*root_pos, local_rot, &mut globals);
        root_positions.push(globals.pos[mapping.root]);
        left_foot_positions.push(globals.pos[mapping.left_foot]);
        right_foot_positions.push(globals.pos[mapping.right_foot]);
        head_rotations.push(mapping.head.map(|idx| globals.rot[idx]));
    }

    let dt = 1.0 / clip.fps;
    let mut frames = Vec::with_capacity(frame_count);
    for i in 0..frame_count {
        let left_contact = infer_foot_contact(&left_foot_positions, i, dt, audit_cfg);
        let right_contact = infer_foot_contact(&right_foot_positions, i, dt, audit_cfg);
        frames.push(AuditFrame {
            time_s: i as f32 * dt,
            root_pos: root_positions[i],
            left_foot_pos: left_foot_positions[i],
            right_foot_pos: right_foot_positions[i],
            left_contact,
            right_contact,
            airborne: !left_contact && !right_contact,
            head_rot: head_rotations[i],
        });
    }
    Ok(frames)
}

fn extract_sparse_keys(frames: &[AuditFrame]) -> Vec<SparseKeyPose> {
    let n = frames.len();
    if n < 2 {
        return Vec::new();
    }
    let stride = n.div_ceil(MAX_REPAIR_KEYS).max(1);
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;
    for i in (stride..n - 1).step_by(stride) {
        keep[i] = true;
    }
    // Preserve contact and flight transitions so locking/ballistics align cleanly.
    for i in 1..n {
        let prev = &frames[i - 1];
        let curr = &frames[i];
        if prev.left_contact != curr.left_contact
            || prev.right_contact != curr.right_contact
            || prev.airborne != curr.airborne
        {
            keep[i - 1] = true;
            keep[i] = true;
        }
    }

    let mut keys = Vec::new();
    for (i, f) in frames.iter().enumerate() {
        if !keep[i] {
            continue;
        }
        let head_rot = match f.head_rot {
            Some(q) if q.is_finite() && q.length_squared() > 1e-12 => q.normalize(),
            _ => Quat::IDENTITY,
        };
        keys.push(SparseKeyPose {
            time_s: f.time_s,
            root_pos: f.root_pos,
            left_foot: f.left_foot_pos,
            right_foot: f.right_foot_pos,
            left_contact: f.left_contact,
            right_contact: f.right_contact,
            airborne: f.airborne,
            head_rot,
        });
    }
    keys
}

fn leg_from_ankle(sk: &Skeleton, ankle: usize) -> Option<Leg> {
    let knee = sk.parents.get(ankle).copied().flatten()?;
    let hip = sk.parents.get(knee).copied().flatten()?;
    if hip == knee || knee == ankle || hip >= sk.len() || knee >= sk.len() || ankle >= sk.len() {
        return None;
    }
    let toe = sk
        .parents
        .iter()
        .position(|p| *p == Some(ankle))
        .unwrap_or(ankle);
    Some(Leg {
        hip,
        knee,
        ankle,
        toe,
    })
}

fn compute_support_drop(
    sk: &Skeleton,
    legs: [Option<Leg>; 2],
    contact: [bool; 2],
    targets: [Vec3; 2],
    globals: &Globals,
    floor_y: f32,
    current_root_y: f32,
) -> f32 {
    let mut drop = 0.0_f32;
    for k in 0..2 {
        let (true, Some(leg)) = (contact[k], legs[k]) else {
            continue;
        };
        let hip = globals.pos[leg.hip];
        let d = hip - targets[k];
        let reach = sk.offsets[leg.knee].length() + sk.offsets[leg.ankle].length() - 0.002;
        let horiz_sq = d.x * d.x + d.z * d.z;
        if reach <= 0.0 || horiz_sq >= reach * reach {
            continue;
        }
        let vertical = (reach * reach - horiz_sq).max(0.0).sqrt();
        drop = drop.max((d.y - vertical).max(0.0));
    }
    drop.min((current_root_y - floor_y).max(0.0))
}

fn attempt_repair(
    sk: &Skeleton,
    frames: &[AuditFrame],
    original_clip: &Clip,
    cfg: &CurriculumConfig,
    audit_cfg: &AuditConfig,
) -> Result<(Vec<AuditFrame>, ClipPhysicsReport, Clip), String> {
    if frames.len() != original_clip.root.len() || frames.len() != original_clip.rot.len() {
        return Err("frame count mismatch between audit frames and clip".to_string());
    }
    let keys = extract_sparse_keys(frames);
    if keys.len() < 2 {
        return Err("insufficient frames for sparse reconstruction".to_string());
    }
    let mapping = detect_bvh_audit_mapping(sk)
        .ok_or_else(|| "could not detect root/foot joints in skeleton".to_string())?;
    let legs = [
        leg_from_ankle(sk, mapping.left_foot),
        leg_from_ankle(sk, mapping.right_foot),
    ];

    let rcfg = ReconstructConfig {
        fps: original_clip.fps,
        floor_y: cfg.floor_y,
        gravity: audit_cfg.gravity,
        lock_planted_feet: true,
        enforce_ballistic_airborne: true,
    };
    let reconstructed = reconstruct_motion(&keys, &[], &rcfg)?;
    let last_reconstructed = reconstructed
        .last()
        .ok_or_else(|| "reconstructed motion is empty".to_string())?;

    let mut clean_clip = original_clip.clone();
    let mut globals = Globals::default();
    let frame_count = clean_clip.root.len();
    for i in 0..frame_count {
        let rep_f = reconstructed.get(i).unwrap_or(last_reconstructed);
        let mut root = rep_f.root_pos;
        if root.y < cfg.floor_y {
            root.y = cfg.floor_y;
        }

        let rot_frame = &mut clean_clip.rot[i];
        if rot_frame.len() != sk.len() {
            return Err("frame joint rotation count does not match skeleton".to_string());
        }
        sk.fk(root, rot_frame, &mut globals);

        let contact = [rep_f.left_contact, rep_f.right_contact];
        let targets = [rep_f.left_foot_pos, rep_f.right_foot_pos];

        if !rep_f.airborne && (contact[0] || contact[1]) {
            let drop = compute_support_drop(sk, legs, contact, targets, &globals, cfg.floor_y, root.y);
            if drop > 0.0 {
                root.y -= drop;
                sk.fk(root, rot_frame, &mut globals);
            }
        }

        for k in 0..2 {
            let Some(leg) = legs[k] else {
                continue;
            };
            let target = if contact[k] {
                Some(targets[k])
            } else if globals.pos[leg.ankle].y < cfg.floor_y {
                let ankle = globals.pos[leg.ankle];
                Some(Vec3::new(ankle.x, targets[k].y.max(cfg.floor_y), ankle.z))
            } else {
                None
            };
            if let Some(goal) = target {
                two_bone(sk, rot_frame, &mut globals, root, leg, goal);
            }
        }

        clean_clip.root[i] = root;
    }

    // Re-audit the actual repaired skeleton clip as the sole acceptance gate.
    let repaired_report = audit_bvh_clip(sk, &clean_clip, audit_cfg)?;
    let repaired_frames = extract_audit_frames(sk, &clean_clip, audit_cfg)?;

    Ok((repaired_frames, repaired_report, clean_clip))
}

fn compute_quality_weight(
    final_skate_mps: f32,
    final_pen_m: f32,
    final_gravity_rmse: f32,
    verdict: ClipVerdict,
    cfg: &CurriculumConfig,
) -> f32 {
    if verdict == ClipVerdict::Rejected {
        return 0.0;
    }
    let skate_lim = sanitize_positive(cfg.max_foot_skate_mps, 0.15);
    let pen_lim = sanitize_positive(cfg.max_penetration_m, 0.01);
    let grav_lim = sanitize_positive(cfg.max_gravity_residual_mps2, 1.5);

    let s = (sanitize_non_negative(final_skate_mps, 0.0) / skate_lim).clamp(0.0, 2.0);
    let p = (sanitize_non_negative(final_pen_m, 0.0) / pen_lim).clamp(0.0, 2.0);
    let g = (sanitize_non_negative(final_gravity_rmse, 0.0) / grav_lim).clamp(0.0, 2.0);

    let penalty = 0.45 * s + 0.45 * p + 0.10 * g;
    let mut factor = (1.0 / (1.0 + penalty)).clamp(0.0, 1.0);
    if verdict == ClipVerdict::RepairedAndAccepted {
        factor *= REPAIRED_QUALITY_FACTOR;
    }
    (cfg.min_weight + (cfg.max_weight - cfg.min_weight) * factor)
        .clamp(cfg.min_weight, cfg.max_weight)
}

fn compute_difficulty(frames: &[AuditFrame]) -> f32 {
    if frames.is_empty() {
        return 0.0;
    }
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut non_planted_acc = 0.0_f64;
    let mut finite_frames = 0usize;

    for f in frames {
        if !f.root_pos.is_finite() {
            continue;
        }
        finite_frames += 1;
        min_y = min_y.min(f.root_pos.y);
        max_y = max_y.max(f.root_pos.y);
        let support_term = if f.airborne || (!f.left_contact && !f.right_contact) {
            1.0
        } else if f.left_contact && f.right_contact {
            0.0
        } else {
            0.5
        };
        non_planted_acc += support_term;
    }

    if finite_frames == 0 {
        return 0.0;
    }

    let mut speed_sum = 0.0_f64;
    let mut speed_count = 0usize;
    let mut omega_sum = 0.0_f64;
    let mut omega_count = 0usize;

    for pair in frames.windows(2) {
        let a = &pair[0];
        let b = &pair[1];
        let dt = b.time_s - a.time_s;
        if !dt.is_finite() || dt <= 0.0 {
            continue;
        }
        if a.root_pos.is_finite() && b.root_pos.is_finite() {
            let v = (b.root_pos - a.root_pos).length() / dt;
            if v.is_finite() {
                speed_sum += f64::from(v);
                speed_count += 1;
            }
        }
        if let (Some(q0), Some(q1)) = (a.head_rot, b.head_rot)
            && q0.is_finite()
            && q1.is_finite()
            && q0.length_squared() > 1e-12
            && q1.length_squared() > 1e-12
        {
            let omega = q0.normalize().angle_between(q1.normalize()) / dt;
            if omega.is_finite() {
                omega_sum += f64::from(omega);
                omega_count += 1;
            }
        }
    }

    let mean_speed = if speed_count > 0 {
        (speed_sum / speed_count as f64) as f32
    } else {
        0.0
    };
    let mean_omega = if omega_count > 0 {
        (omega_sum / omega_count as f64) as f32
    } else {
        0.0
    };
    let vert_travel = if min_y.is_finite() && max_y.is_finite() {
        (max_y - min_y).max(0.0)
    } else {
        0.0
    };
    let non_planted_ratio = (non_planted_acc / finite_frames as f64) as f32;

    let norm_speed = (mean_speed / 3.0).clamp(0.0, 1.0);
    let norm_omega = (mean_omega / 4.0).clamp(0.0, 1.0);
    let norm_vert = (vert_travel / 0.6).clamp(0.0, 1.0);

    (0.35 * norm_speed + 0.25 * norm_omega + 0.20 * norm_vert + 0.20 * non_planted_ratio)
        .clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    fn test_humanoid_skeleton() -> Skeleton {
        let mut names = Vec::new();
        let mut parents = Vec::new();
        let mut offsets = Vec::new();

        let mut push = |name: &str, parent: Option<usize>, offset: Vec3| -> usize {
            let idx = names.len();
            names.push(name.to_string());
            parents.push(parent);
            offsets.push(offset);
            idx
        };

        let hips = push("Hips", None, Vec3::ZERO);
        let spine1 = push("Spine1", Some(hips), Vec3::new(0.0, 0.10, 0.0));
        let spine2 = push("Spine2", Some(spine1), Vec3::new(0.0, 0.12, 0.0));
        let chest = push("Chest", Some(spine2), Vec3::new(0.0, 0.14, 0.0));
        let neck1 = push("Neck1", Some(chest), Vec3::new(0.0, 0.16, 0.0));
        let neck2 = push("Neck2", Some(neck1), Vec3::new(0.0, 0.06, 0.0));
        let _head = push("Head", Some(neck2), Vec3::new(0.0, 0.08, 0.0));

        let l_sh = push("LeftShoulder", Some(chest), Vec3::new(-0.08, 0.12, 0.0));
        let l_arm = push("LeftArm", Some(l_sh), Vec3::new(-0.12, 0.0, 0.0));
        let l_fore = push("LeftForeArm", Some(l_arm), Vec3::new(-0.26, 0.0, 0.0));
        let _l_hand = push("LeftHand", Some(l_fore), Vec3::new(-0.24, 0.0, 0.0));

        let r_sh = push("RightShoulder", Some(chest), Vec3::new(0.08, 0.12, 0.0));
        let r_arm = push("RightArm", Some(r_sh), Vec3::new(0.12, 0.0, 0.0));
        let r_fore = push("RightForeArm", Some(r_arm), Vec3::new(0.26, 0.0, 0.0));
        let _r_hand = push("RightHand", Some(r_fore), Vec3::new(0.24, 0.0, 0.0));

        let l_leg = push("LeftLeg", Some(hips), Vec3::new(-0.10, -0.05, 0.0));
        let l_shin = push("LeftShin", Some(l_leg), Vec3::new(0.0, -0.42, 0.0));
        let l_foot = push("LeftFoot", Some(l_shin), Vec3::new(0.0, -0.43, 0.0));
        let _l_toe = push("LeftToeBase", Some(l_foot), Vec3::new(0.0, 0.0, 0.12));

        let r_leg = push("RightLeg", Some(hips), Vec3::new(0.10, -0.05, 0.0));
        let r_shin = push("RightShin", Some(r_leg), Vec3::new(0.0, -0.42, 0.0));
        let r_foot = push("RightFoot", Some(r_shin), Vec3::new(0.0, -0.43, 0.0));
        let _r_toe = push("RightToeBase", Some(r_foot), Vec3::new(0.0, 0.0, 0.12));

        Skeleton {
            names,
            parents,
            offsets,
        }
    }

    fn clean_idle_clip(sk: &Skeleton, frames: usize, fps: f32) -> Clip {
        let j = sk.len();
        Clip {
            fps,
            root: vec![Vec3::new(0.0, 0.90, 0.0); frames],
            rot: vec![vec![Quat::IDENTITY; j]; frames],
        }
    }

    fn dynamic_walk_clip(sk: &Skeleton, frames: usize, fps: f32) -> Clip {
        let j = sk.len();
        let head_idx = sk.find(&["Head"]).unwrap();
        let mut root = Vec::with_capacity(frames);
        let mut rot = Vec::with_capacity(frames);
        for i in 0..frames {
            let t = i as f32 / fps;
            let bob = 0.08 * (2.0 * PI * t).sin().abs();
            root.push(Vec3::new(0.0, 1.02 + bob, t * 1.4));
            let mut r = vec![Quat::IDENTITY; j];
            r[head_idx] = Quat::from_rotation_y(0.35 * (2.0 * PI * t).sin());
            rot.push(r);
        }
        Clip { fps, root, rot }
    }

    #[test]
    fn clean_clip_is_accepted_with_high_quality_weight() {
        let sk = test_humanoid_skeleton();
        let clip = clean_idle_clip(&sk, 30, 30.0);
        let mut builder = CurriculumBuilder::default();
        let rec = builder.ingest_clip("idle_clean", &sk, &clip);

        assert_eq!(rec.verdict, ClipVerdict::Accepted);
        assert_eq!(rec.frame_count, 30);
        assert!((rec.quality_weight - 2.0).abs() < 1e-4);
        assert!(rec.final_max_skate_mps < 1e-5);
        assert!(rec.final_max_penetration_m < 1e-5);
        assert!(rec.emitted_pairs > 0);

        let (pairs_out, report) = builder.finalize();
        assert_eq!(report.accepted, 1);
        assert_eq!(report.repaired_and_accepted, 0);
        assert_eq!(report.rejected, 0);
        assert_eq!(pairs_out.len(), rec.emitted_pairs);
    }

    #[test]
    fn salvageable_skate_and_penetration_clip_is_repaired_and_accepted() {
        let sk = test_humanoid_skeleton();
        let j = sk.len();
        let fps = 30.0;
        let n = 30;
        let mut root = Vec::with_capacity(n);
        let rot = vec![vec![Quat::IDENTITY; j]; n];
        for i in 0..n {
            let t = i as f32 / fps;
            // Feet sit 2 cm below floor and slide at 0.25 m/s (above 0.15 limit, within contact inference).
            root.push(Vec3::new(0.25 * t, 0.88, 0.0));
        }
        let clip = Clip { fps, root, rot };

        let cfg = CurriculumConfig {
            attempt_auto_repair: true,
            ..CurriculumConfig::default()
        };
        let audit_cfg = cfg.audit_config();
        let initial_frames = extract_audit_frames(&sk, &clip, &audit_cfg).unwrap();
        let (_rep_frames, rep_report, clean_clip) =
            attempt_repair(&sk, &initial_frames, &clip, &cfg, &audit_cfg).unwrap();
        let direct_reaudit = audit_bvh_clip(&sk, &clean_clip, &audit_cfg).unwrap();
        assert!(direct_reaudit.passed, "clean_clip failed real audit: {:?}", direct_reaudit.issues);
        assert_eq!(direct_reaudit, rep_report);
        assert!(
            clean_clip
                .rot
                .iter()
                .any(|frame| frame.iter().any(|&q| q.angle_between(Quat::IDENTITY) > 1e-3)),
            "expected two-bone leg IK to modify joint rotations"
        );

        let mut builder = CurriculumBuilder::new(cfg);
        let rec = builder.ingest_clip("skate_mild", &sk, &clip);

        assert_eq!(rec.verdict, ClipVerdict::RepairedAndAccepted, "reason: {}", rec.reason);
        assert!(rec.initial_max_penetration_m > 0.015);
        assert!(rec.initial_max_skate_mps > 0.15);
        assert!((rec.final_max_penetration_m - direct_reaudit.max_penetration_m).abs() <= 1e-6);
        assert!((rec.final_max_skate_mps - direct_reaudit.max_foot_skate_mps).abs() <= 1e-6);
        assert!(rec.final_max_penetration_m <= audit_cfg.max_penetration_m);
        assert!(rec.final_max_skate_mps <= audit_cfg.max_foot_skate_mps);
        assert!(rec.quality_weight > 0.25);
        assert!(rec.quality_weight < 2.0);
        assert!(rec.emitted_pairs > 0);
    }

    #[test]
    fn empty_and_nan_clips_are_hard_rejected() {
        let sk = test_humanoid_skeleton();
        let mut builder = CurriculumBuilder::default();

        let empty = Clip {
            fps: 30.0,
            root: Vec::new(),
            rot: Vec::new(),
        };
        let rec_empty = builder.ingest_clip("empty", &sk, &empty);
        assert_eq!(rec_empty.verdict, ClipVerdict::Rejected);
        assert_eq!(rec_empty.emitted_pairs, 0);
        assert_eq!(rec_empty.quality_weight, 0.0);

        let mut nan_clip = clean_idle_clip(&sk, 10, 30.0);
        nan_clip.root[5].y = f32::NAN;
        let rec_nan = builder.ingest_clip("nan_root", &sk, &nan_clip);
        assert_eq!(rec_nan.verdict, ClipVerdict::Rejected);
        assert_eq!(rec_nan.emitted_pairs, 0);

        let (_pairs_out, report) = builder.finalize();
        assert_eq!(report.total_clips, 2);
        assert_eq!(report.rejected, 2);
        assert_eq!(report.total_pairs, 0);
    }

    #[test]
    fn parse_ajian_manifest_accepts_mit_audit_and_catalog_schemas() {
        let audit_json = r#"{
            "schema": "foreplay.instinct.audit_manifest.v1",
            "count": 2,
            "entries": [
                {
                    "id": "AC01_001",
                    "bvh_path": "AC01/001.bvh",
                    "sha256_bvh": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                    "frames": 120,
                    "seconds": 2.0,
                    "featured": true
                },
                {
                    "id": "AC03_004",
                    "bvh_path": "AC03/004.bvh",
                    "sha256_bvh": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                    "frames": 90,
                    "seconds": 1.5,
                    "featured": false,
                    "license": "MIT"
                }
            ]
        }"#;

        let parsed = parse_ajian_manifest_json(audit_json).unwrap();
        assert_eq!(parsed.len(), 2);
        assert!(parsed[0].is_commercial_safe());
        assert!(parsed[0].featured);
        assert_eq!(parsed[1].id, "AC03_004");
        assert!(!parsed[1].featured);

        let catalog_json = r#"{
            "motions": [
                {
                    "id": "AC01_002",
                    "en": "Wave hello",
                    "featured": "1",
                    "is_featured": true,
                    "frames": 60,
                    "seconds": 1.0,
                    "bvh": "AC01/002.bvh",
                    "json": "AC01/002.json"
                }
            ]
        }"#;
        let parsed_cat = parse_ajian_manifest_json(catalog_json).unwrap();
        assert_eq!(parsed_cat.len(), 1);
        assert!(parsed_cat[0].featured);
    }

    #[test]
    fn parse_ajian_manifest_hard_blocks_ac02_and_non_commercial() {
        let ac02_id = r#"{
            "schema": "foreplay.instinct.audit_manifest.v1",
            "entries": [
                { "id": "AC01_001", "bvh_path": "AC01/001.bvh" },
                { "id": "AC02_007", "bvh_path": "AC02/007.bvh" }
            ]
        }"#;
        let err = parse_ajian_manifest_json(ac02_id).unwrap_err();
        assert!(err.contains("AC02"), "unexpected error: {err}");
        assert!(err.to_ascii_lowercase().contains("blocked"), "unexpected error: {err}");

        let ac02_url = r#"[
            { "id": "SAFE_001", "url": "https://example.com/motions/ac02_dance.bvh" }
        ]"#;
        let err_url = parse_ajian_manifest_json(ac02_url).unwrap_err();
        assert!(err_url.contains("AC02"), "unexpected error: {err_url}");

        let nc_flag = r#"{
            "clips": [
                { "id": "AC05_001", "bvh_path": "AC05/001.bvh", "license": "CC-BY-NC-4.0" }
            ]
        }"#;
        let err_nc = parse_ajian_manifest_json(nc_flag).unwrap_err();
        assert!(err_nc.to_ascii_lowercase().contains("blocked"), "unexpected error: {err_nc}");

        let commercial_false = r#"[
            { "id": "AC06_001", "bvh_path": "AC06/001.bvh", "commercial_ok": false }
        ]"#;
        let err_cf = parse_ajian_manifest_json(commercial_false).unwrap_err();
        assert!(err_cf.to_ascii_lowercase().contains("blocked"), "unexpected error: {err_cf}");

        // Percent-encoded and double-encoded path traversal.
        for bad_path in [
            "%2e%2e/secret.bvh",
            "%252e%252e/secret.bvh",
            "/etc/passwd",
            "%2fetc%2fpasswd",
            "\\\\server\\share\\clip.bvh",
            "C:/Windows/System32/clip.bvh",
        ] {
            let payload = serde_json::json!([
                { "id": "SAFE_001", "bvh_path": bad_path }
            ])
            .to_string();
            let err = parse_ajian_manifest_json(&payload).unwrap_err();
            assert!(
                err.to_ascii_lowercase().contains("blocked"),
                "expected block for path {bad_path}, got: {err}"
            );
        }

        // Percent-encoded and separator-obfuscated AC02 tokens.
        for bad_id in ["%61c02", "%2561c02", "ac_02", "ac-02", "ac.02", "ac 02"] {
            let payload = format!(r#"[{{ "id": "{bad_id}", "bvh_path": "AC01/001.bvh" }}]"#);
            let err = parse_ajian_manifest_json(&payload).unwrap_err();
            assert!(
                err.contains("AC02"),
                "expected AC02 block for id {bad_id}, got: {err}"
            );
        }

        // Expanded copyleft, proprietary, and non-commercial license markers.
        for bad_license in [
            "AGPL-3.0",
            "GPL-3.0-only",
            "CC-BY-SA-4.0",
            "CC-BY-ND-4.0",
            "Proprietary",
            "All Rights Reserved",
            "NonCommercial",
        ] {
            let payload = format!(
                r#"[{{ "id": "AC08_001", "bvh_path": "AC08/001.bvh", "license": "{bad_license}" }}]"#
            );
            let err = parse_ajian_manifest_json(&payload).unwrap_err();
            assert!(
                err.to_ascii_lowercase().contains("blocked"),
                "expected block for license {bad_license}, got: {err}"
            );
        }
    }

    #[test]
    fn curriculum_pairs_are_sorted_easy_to_hard() {
        let sk = test_humanoid_skeleton();
        let easy = clean_idle_clip(&sk, 30, 30.0);
        let hard = dynamic_walk_clip(&sk, 30, 30.0);

        let mut builder = CurriculumBuilder::new(CurriculumConfig {
            max_pairs_per_clip: 8,
            ..CurriculumConfig::default()
        });
        // Ingest hard clip first to verify sorting reverses order cleanly.
        let rec_hard = builder.ingest_clip("hard_walk", &sk, &hard);
        let rec_easy = builder.ingest_clip("easy_idle", &sk, &easy);

        assert_ne!(rec_hard.verdict, ClipVerdict::Rejected, "hard reason: {}", rec_hard.reason);
        assert_eq!(rec_easy.verdict, ClipVerdict::Accepted);
        assert!(rec_easy.difficulty < rec_hard.difficulty);

        let (pairs_out, report) = builder.finalize();
        assert!(pairs_out.len() >= 4);
        assert_eq!(report.total_pairs, pairs_out.len());
        for w in pairs_out.windows(2) {
            assert!(
                w[0].difficulty <= w[1].difficulty,
                "pairs out of order: {} > {}",
                w[0].difficulty,
                w[1].difficulty
            );
        }
        assert_eq!(pairs_out.first().unwrap().source_clip, "easy_idle");
        assert_eq!(pairs_out.last().unwrap().source_clip, "hard_walk");
    }

    #[test]
    fn curriculum_report_json_round_trips() {
        let sk = test_humanoid_skeleton();
        let clip = clean_idle_clip(&sk, 15, 30.0);
        let mut builder = CurriculumBuilder::default();
        builder.ingest_clip("idle_a", &sk, &clip);
        let (_pairs_out, report) = builder.finalize();

        let json = report.to_json().unwrap();
        let decoded: CurriculumReport = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, report);
    }
}
