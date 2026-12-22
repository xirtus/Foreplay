// SPDX-License-Identifier: GPL-3.0-only
//! Persisted, hash-checked Tessera / Continuum / MatSynth trim evidence rows.
//!
//! The rows live in `docs/design/continuum-scorecard-v1/scorecard.json`
//! (closure board Wave I P-08). Each row names an existing receipt, its
//! SHA-256, a proof-scoped verdict, a host tier, metrics and explicit
//! limitations.
//!
//! Evaluation is fail-closed: a missing receipt, a digest mismatch, a
//! malformed JSON receipt, or a metric/asset literal that does not occur
//! verbatim in the receipt turns that row's effective verdict into
//! [`ContinuumScorecardVerdict::Fail`], and [`ContinuumScorecard::all_pass`]
//! then returns `false`. Manifest structure errors (bad schema, missing
//! fields, unknown fields, duplicate row ids, unsafe paths, bad verdict
//! strings) are rejected by [`ContinuumScorecard::parse`].
//!
//! A `PASS` verdict is proof-scoped: it means the named receipt supports its
//! stated claim on the recorded host. It is not a "complete", "supersedes"
//! or AAA claim, and rows record the absence of confidence intervals in
//! their `uncertainty` field rather than inventing one.

use std::collections::BTreeSet;
use std::fmt;
use std::fs;
use std::path::{Component, Path, PathBuf};

use foreplay_export::cook_artifact::Sha256Digest;
use serde_json::{Map, Value};

/// Schema string required at the top of the scorecard manifest.
pub const CONTINUUM_SCORECARD_SCHEMA: &str = "foreplay.continuum-scorecard.v1";

/// Repository-relative path of the persisted scorecard manifest.
pub const CONTINUUM_SCORECARD_MANIFEST: &str = "docs/design/continuum-scorecard-v1/scorecard.json";

/// Verdict carried by a scorecard row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContinuumScorecardVerdict {
    /// The named receipt supports the row's claim within its stated scope.
    Pass,
    /// The receipt contradicts the claim, or the receipt failed integrity checks.
    Fail,
    /// No trustworthy measurement exists for the claim.
    NotMeasured,
}

impl ContinuumScorecardVerdict {
    /// The exact spelling used in the persisted manifest and Markdown table.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Fail => "FAIL",
            Self::NotMeasured => "NOT_MEASURED",
        }
    }
}

/// One measured (or explicitly unmeasured) value cited from a receipt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContinuumScorecardMetric {
    /// Metric name, e.g. `mask_iou`.
    pub name: String,
    /// Raw literal copied from the receipt; evaluation checks it occurs there.
    pub value: String,
    /// Optional gate/threshold text from the claim.
    pub gate: Option<String>,
}

/// One evaluated scorecard row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContinuumScorecardRow {
    /// Stable, lowercase row identifier (`system.claim`).
    pub row_id: String,
    /// `Tessera`, `Continuum` or `MatSynth`.
    pub system: String,
    /// The proof-scoped claim being scored.
    pub claim: String,
    /// Receipt directory/identifier (e.g. `tessera-gate-t-v1`).
    pub receipt_id: String,
    /// Repository-relative path of the raw receipt.
    pub receipt_path: String,
    /// SHA-256 of the receipt bytes as pinned in the manifest.
    pub receipt_sha256: String,
    /// Verdict written in the manifest.
    pub declared_verdict: ContinuumScorecardVerdict,
    /// Verdict after receipt/hash/parser checks: integrity failure forces `Fail`.
    pub effective_verdict: ContinuumScorecardVerdict,
    /// What the verdict does and does not cover.
    pub scope: String,
    /// Hardware tier from the completion report (`T0`, `T1` or `T2`).
    pub host_tier: String,
    /// Host/adapter description recorded by the receipt.
    pub host: String,
    /// Whether the receipt recorded a hardware-accelerated adapter.
    pub hardware_accelerated: bool,
    /// Scene/asset description, including a digest where the receipt has one.
    pub asset: String,
    /// Optional asset/scene digest literal that must occur in the receipt.
    pub asset_hash: Option<String>,
    /// Baseline / control version used by the claim.
    pub baseline: String,
    /// Explicit confidence-interval / uncertainty statement (never invented).
    pub uncertainty: String,
    /// Metrics cited from the receipt.
    pub metrics: Vec<ContinuumScorecardMetric>,
    /// Explicit limitations copied from or summarizing the receipt.
    pub limitations: Vec<String>,
    /// `true` iff the receipt was readable, parsed and matched its pinned digest.
    pub receipt_verified: bool,
    /// SHA-256 actually observed on disk, when the receipt was readable.
    pub actual_receipt_sha256: Option<String>,
    /// Human-readable integrity failures; empty iff `receipt_verified`.
    pub integrity_failures: Vec<String>,
}

impl ContinuumScorecardRow {
    /// `true` iff this row passed all receipt/hash/parser checks.
    #[must_use]
    pub fn verified(&self) -> bool {
        self.receipt_verified
    }

    /// `true` iff the evaluated verdict is `PASS`.
    #[must_use]
    pub fn passed(&self) -> bool {
        self.effective_verdict == ContinuumScorecardVerdict::Pass
    }
}

/// Effective verdict counts over all rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ContinuumScorecardCounts {
    /// Rows whose effective verdict is `PASS`.
    pub pass: usize,
    /// Rows whose effective verdict is `FAIL` (including integrity failures).
    pub fail: usize,
    /// Rows whose effective verdict is `NOT_MEASURED`.
    pub not_measured: usize,
}

/// Fail-closed scorecard for Tessera / Continuum / MatSynth trim evidence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContinuumScorecard {
    /// Manifest schema, always [`CONTINUUM_SCORECARD_SCHEMA`] when loaded.
    pub schema: String,
    /// Manifest description text.
    pub description: String,
    /// Evaluated rows in manifest order.
    pub rows: Vec<ContinuumScorecardRow>,
}

/// Manifest/IO error. Receipt integrity problems are row failures, not this error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContinuumScorecardError {
    message: String,
}

impl ContinuumScorecardError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// The error text.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for ContinuumScorecardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ContinuumScorecardError {}

impl ContinuumScorecard {
    /// Load the scorecard from `repo_root/docs/design/continuum-scorecard-v1/scorecard.json`.
    ///
    /// # Errors
    ///
    /// Returns a [`ContinuumScorecardError`] when the manifest is missing,
    /// unreadable, not valid JSON, or structurally malformed. Receipt
    /// integrity failures are recorded as effective `FAIL` rows instead.
    pub fn load(repo_root: &Path) -> Result<Self, ContinuumScorecardError> {
        Self::load_manifest(repo_root, Path::new(CONTINUUM_SCORECARD_MANIFEST))
    }

    /// Load the scorecard from an explicit manifest path (relative to `repo_root`
    /// or absolute).
    ///
    /// # Errors
    ///
    /// Same failure modes as [`Self::load`].
    pub fn load_manifest(
        repo_root: &Path,
        manifest_path: &Path,
    ) -> Result<Self, ContinuumScorecardError> {
        let full_path = if manifest_path.is_absolute() {
            manifest_path.to_path_buf()
        } else {
            repo_root.join(manifest_path)
        };
        let text = fs::read_to_string(&full_path).map_err(|error| {
            ContinuumScorecardError::new(format!(
                "cannot read scorecard manifest {}: {error}",
                full_path.display()
            ))
        })?;
        Self::parse(repo_root, &text)
    }

    /// Parse a manifest string and evaluate every row against receipts under
    /// `repo_root`.
    ///
    /// # Errors
    ///
    /// Rejects invalid JSON, the wrong schema, unknown/missing/wrongly typed
    /// fields, duplicate row ids, verdicts outside `PASS|FAIL|NOT_MEASURED`,
    /// malformed SHA-256 pins, absolute or `..` receipt paths, non-`.json`/`.md`
    /// receipts, and empty metric/limitation lists.
    pub fn parse(repo_root: &Path, manifest_text: &str) -> Result<Self, ContinuumScorecardError> {
        let value: Value = serde_json::from_str(manifest_text).map_err(|error| {
            ContinuumScorecardError::new(format!("scorecard manifest is not valid JSON: {error}"))
        })?;
        let object = object(&value, "scorecard")?;
        reject_unknown(object, &["schema", "description", "rows"], "scorecard")?;

        let schema = required_string(object, "schema", "scorecard")?;
        if schema != CONTINUUM_SCORECARD_SCHEMA {
            return Err(ContinuumScorecardError::new(format!(
                "scorecard: unsupported schema `{schema}` (expected `{CONTINUUM_SCORECARD_SCHEMA}`)"
            )));
        }
        let description = optional_string(object, "description", "scorecard")?.unwrap_or_default();
        let rows_value = object
            .get("rows")
            .ok_or_else(|| {
                ContinuumScorecardError::new("scorecard: missing required field `rows`")
            })?
            .as_array()
            .ok_or_else(|| ContinuumScorecardError::new("scorecard: `rows` must be an array"))?;
        if rows_value.is_empty() {
            return Err(ContinuumScorecardError::new(
                "scorecard: `rows` must contain at least one row",
            ));
        }

        let mut rows = Vec::with_capacity(rows_value.len());
        let mut seen_ids = BTreeSet::new();
        for (index, item) in rows_value.iter().enumerate() {
            let mut row = parse_row(item, index)?;
            if !seen_ids.insert(row.row_id.clone()) {
                return Err(ContinuumScorecardError::new(format!(
                    "scorecard: duplicate row_id `{}`",
                    row.row_id
                )));
            }
            evaluate_row(repo_root, &mut row);
            rows.push(row);
        }

        Ok(Self {
            schema,
            description,
            rows,
        })
    }

    /// Find a row by its stable id.
    #[must_use]
    pub fn row(&self, row_id: &str) -> Option<&ContinuumScorecardRow> {
        self.rows.iter().find(|row| row.row_id == row_id)
    }

    /// Count effective verdicts over all rows.
    #[must_use]
    pub fn counts(&self) -> ContinuumScorecardCounts {
        let mut counts = ContinuumScorecardCounts::default();
        for row in &self.rows {
            match row.effective_verdict {
                ContinuumScorecardVerdict::Pass => counts.pass += 1,
                ContinuumScorecardVerdict::Fail => counts.fail += 1,
                ContinuumScorecardVerdict::NotMeasured => counts.not_measured += 1,
            }
        }
        counts
    }

    /// `true` iff the scorecard is non-empty and every row is a verified `PASS`.
    ///
    /// This is deliberately strict: one `NOT_MEASURED` or `FAIL` row, or an
    /// integrity failure, makes the aggregate `false`.
    #[must_use]
    pub fn all_pass(&self) -> bool {
        !self.rows.is_empty()
            && self
                .rows
                .iter()
                .all(|row| row.receipt_verified && row.passed())
    }

    /// Render the complete evaluated scorecard as a GitHub-flavoured Markdown table.
    ///
    /// This is the reference "dump": it includes receipt path/hash, verdict,
    /// host tier, metrics, scope, uncertainty and every explicit limitation.
    #[must_use]
    pub fn to_markdown_table(&self) -> String {
        let mut out = String::with_capacity(4096);
        out.push_str(
            "| Row | Verdict | Host tier | Receipt (id, path, sha256) | Metrics | Scope / CI | Limitations |\n",
        );
        out.push_str("| :--- | :---: | :---: | :--- | :--- | :--- | :--- |\n");
        for row in &self.rows {
            let verdict = if row.receipt_verified {
                row.effective_verdict.as_str().to_string()
            } else {
                "FAIL (integrity)".to_string()
            };
            let receipt = format!(
                "`{}`<br>`{}`<br>`{}`",
                row.receipt_id, row.receipt_path, row.receipt_sha256
            );
            let metrics = row
                .metrics
                .iter()
                .map(|metric| match &metric.gate {
                    Some(gate) => format!("{} = {} ({gate})", metric.name, metric.value),
                    None => format!("{} = {}", metric.name, metric.value),
                })
                .collect::<Vec<_>>()
                .join("<br>");
            let scope = format!("{}<br>CI / uncertainty: {}", row.scope, row.uncertainty);
            let limitations = row.limitations.join("<br>");
            out.push_str(&format!(
                "| `{}` | {} | {} | {} | {} | {} | {} |\n",
                markdown_cell(&row.row_id),
                verdict,
                markdown_cell(&row.host_tier),
                markdown_cell(&receipt),
                markdown_cell(&metrics),
                markdown_cell(&scope),
                markdown_cell(&limitations)
            ));
        }
        let counts = self.counts();
        out.push_str(&format!(
            "\n**Effective verdicts:** {} PASS, {} FAIL, {} NOT_MEASURED. **all_pass:** {}\n",
            counts.pass,
            counts.fail,
            counts.not_measured,
            self.all_pass()
        ));
        out
    }
}

fn markdown_cell(text: &str) -> String {
    text.replace('|', "\\|").replace('\n', " ")
}

fn object<'a>(
    value: &'a Value,
    what: &str,
) -> Result<&'a Map<String, Value>, ContinuumScorecardError> {
    value
        .as_object()
        .ok_or_else(|| ContinuumScorecardError::new(format!("{what}: expected a JSON object")))
}

fn reject_unknown(
    object: &Map<String, Value>,
    allowed: &[&str],
    what: &str,
) -> Result<(), ContinuumScorecardError> {
    for key in object.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(ContinuumScorecardError::new(format!(
                "{what}: unknown field `{key}`"
            )));
        }
    }
    Ok(())
}

fn required_string(
    object: &Map<String, Value>,
    key: &str,
    what: &str,
) -> Result<String, ContinuumScorecardError> {
    match object.get(key) {
        Some(Value::String(text)) if !text.trim().is_empty() => Ok(text.clone()),
        Some(Value::String(_)) => Err(ContinuumScorecardError::new(format!(
            "{what}: field `{key}` must not be empty"
        ))),
        Some(_) => Err(ContinuumScorecardError::new(format!(
            "{what}: field `{key}` must be a string"
        ))),
        None => Err(ContinuumScorecardError::new(format!(
            "{what}: missing required field `{key}`"
        ))),
    }
}

fn optional_string(
    object: &Map<String, Value>,
    key: &str,
    what: &str,
) -> Result<Option<String>, ContinuumScorecardError> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) if !text.trim().is_empty() => Ok(Some(text.clone())),
        Some(Value::String(_)) => Err(ContinuumScorecardError::new(format!(
            "{what}: field `{key}` must not be empty when present"
        ))),
        Some(_) => Err(ContinuumScorecardError::new(format!(
            "{what}: field `{key}` must be a string"
        ))),
    }
}

fn required_bool(
    object: &Map<String, Value>,
    key: &str,
    what: &str,
) -> Result<bool, ContinuumScorecardError> {
    match object.get(key) {
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => Err(ContinuumScorecardError::new(format!(
            "{what}: field `{key}` must be a boolean"
        ))),
        None => Err(ContinuumScorecardError::new(format!(
            "{what}: missing required field `{key}`"
        ))),
    }
}

fn is_lowercase_sha256(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn validate_row_id(row_id: &str, what: &str) -> Result<(), ContinuumScorecardError> {
    let valid = !row_id.is_empty()
        && row_id.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'.' | b'_' | b'-')
        });
    if valid {
        Ok(())
    } else {
        Err(ContinuumScorecardError::new(format!(
            "{what}: row_id `{row_id}` must be lowercase [a-z0-9._-]+"
        )))
    }
}

fn validate_receipt_path(receipt_path: &str, what: &str) -> Result<(), ContinuumScorecardError> {
    let path = Path::new(receipt_path);
    if path.is_absolute() {
        return Err(ContinuumScorecardError::new(format!(
            "{what}: receipt_path `{receipt_path}` must be repository-relative"
        )));
    }
    let mut has_normal_component = false;
    for component in path.components() {
        match component {
            Component::Normal(_) => has_normal_component = true,
            Component::CurDir => {}
            _ => {
                return Err(ContinuumScorecardError::new(format!(
                    "{what}: receipt_path `{receipt_path}` escapes or is not a clean relative path"
                )));
            }
        }
    }
    if !has_normal_component {
        return Err(ContinuumScorecardError::new(format!(
            "{what}: receipt_path `{receipt_path}` has no file component"
        )));
    }
    let extension = path.extension().and_then(|extension| extension.to_str());
    if !matches!(extension, Some("json" | "md")) {
        return Err(ContinuumScorecardError::new(format!(
            "{what}: receipt_path `{receipt_path}` must name a .json or .md receipt"
        )));
    }
    Ok(())
}

fn parse_row(
    value: &Value,
    index: usize,
) -> Result<ContinuumScorecardRow, ContinuumScorecardError> {
    let what = format!("scorecard.rows[{index}]");
    let row_object = object(value, &what)?;
    reject_unknown(
        row_object,
        &[
            "row_id",
            "system",
            "claim",
            "receipt_id",
            "receipt_path",
            "receipt_sha256",
            "verdict",
            "scope",
            "host_tier",
            "host",
            "hardware_accelerated",
            "asset",
            "asset_hash",
            "baseline",
            "uncertainty",
            "metrics",
            "limitations",
        ],
        &what,
    )?;

    let row_id = required_string(row_object, "row_id", &what)?;
    validate_row_id(&row_id, &what)?;

    let system = required_string(row_object, "system", &what)?;
    if !matches!(system.as_str(), "Tessera" | "Continuum" | "MatSynth") {
        return Err(ContinuumScorecardError::new(format!(
            "{what}: system `{system}` must be Tessera, Continuum or MatSynth"
        )));
    }

    let verdict_text = required_string(row_object, "verdict", &what)?;
    let declared_verdict = match verdict_text.as_str() {
        "PASS" => ContinuumScorecardVerdict::Pass,
        "FAIL" => ContinuumScorecardVerdict::Fail,
        "NOT_MEASURED" => ContinuumScorecardVerdict::NotMeasured,
        other => {
            return Err(ContinuumScorecardError::new(format!(
                "{what}: verdict `{other}` must be PASS, FAIL or NOT_MEASURED"
            )));
        }
    };

    let host_tier = required_string(row_object, "host_tier", &what)?;
    if !matches!(host_tier.as_str(), "T0" | "T1" | "T2") {
        return Err(ContinuumScorecardError::new(format!(
            "{what}: host_tier `{host_tier}` must be T0, T1 or T2"
        )));
    }

    let receipt_path = required_string(row_object, "receipt_path", &what)?;
    validate_receipt_path(&receipt_path, &what)?;
    let receipt_sha256 = required_string(row_object, "receipt_sha256", &what)?;
    if !is_lowercase_sha256(&receipt_sha256) {
        return Err(ContinuumScorecardError::new(format!(
            "{what}: receipt_sha256 `{receipt_sha256}` must be 64 lowercase hex characters"
        )));
    }

    let metrics_value = row_object
        .get("metrics")
        .ok_or_else(|| {
            ContinuumScorecardError::new(format!("{what}: missing required field `metrics`"))
        })?
        .as_array()
        .ok_or_else(|| {
            ContinuumScorecardError::new(format!("{what}: `metrics` must be an array"))
        })?;
    if metrics_value.is_empty() {
        return Err(ContinuumScorecardError::new(format!(
            "{what}: `metrics` must contain at least one metric"
        )));
    }
    let mut metrics = Vec::with_capacity(metrics_value.len());
    for (metric_index, metric_value) in metrics_value.iter().enumerate() {
        let metric_what = format!("{what}.metrics[{metric_index}]");
        let metric_object = object(metric_value, &metric_what)?;
        reject_unknown(metric_object, &["name", "value", "gate"], &metric_what)?;
        metrics.push(ContinuumScorecardMetric {
            name: required_string(metric_object, "name", &metric_what)?,
            value: required_string(metric_object, "value", &metric_what)?,
            gate: optional_string(metric_object, "gate", &metric_what)?,
        });
    }

    let limitations_value = row_object
        .get("limitations")
        .ok_or_else(|| {
            ContinuumScorecardError::new(format!("{what}: missing required field `limitations`"))
        })?
        .as_array()
        .ok_or_else(|| {
            ContinuumScorecardError::new(format!("{what}: `limitations` must be an array"))
        })?;
    if limitations_value.is_empty() {
        return Err(ContinuumScorecardError::new(format!(
            "{what}: `limitations` must contain at least one explicit limitation"
        )));
    }
    let mut limitations = Vec::with_capacity(limitations_value.len());
    for (limitation_index, limitation_value) in limitations_value.iter().enumerate() {
        let limitation = limitation_value
            .as_str()
            .filter(|text| !text.trim().is_empty())
            .ok_or_else(|| {
                ContinuumScorecardError::new(format!(
                    "{what}.limitations[{limitation_index}]: must be a non-empty string"
                ))
            })?;
        limitations.push(limitation.to_string());
    }

    Ok(ContinuumScorecardRow {
        row_id,
        system,
        claim: required_string(row_object, "claim", &what)?,
        receipt_id: required_string(row_object, "receipt_id", &what)?,
        receipt_path,
        receipt_sha256,
        declared_verdict,
        effective_verdict: declared_verdict,
        scope: required_string(row_object, "scope", &what)?,
        host_tier,
        host: required_string(row_object, "host", &what)?,
        hardware_accelerated: required_bool(row_object, "hardware_accelerated", &what)?,
        asset: required_string(row_object, "asset", &what)?,
        asset_hash: optional_string(row_object, "asset_hash", &what)?,
        baseline: required_string(row_object, "baseline", &what)?,
        uncertainty: required_string(row_object, "uncertainty", &what)?,
        metrics,
        limitations,
        receipt_verified: false,
        actual_receipt_sha256: None,
        integrity_failures: Vec::new(),
    })
}

fn evaluate_row(repo_root: &Path, row: &mut ContinuumScorecardRow) {
    let mut failures = Vec::new();
    let receipt_full_path = repo_root.join(Path::new(&row.receipt_path));
    let bytes = match fs::read(&receipt_full_path) {
        Ok(bytes) => bytes,
        Err(error) => {
            failures.push(format!(
                "receipt unreadable at `{}`: {error}",
                row.receipt_path
            ));
            row.actual_receipt_sha256 = None;
            row.receipt_verified = false;
            row.integrity_failures = failures;
            row.effective_verdict = ContinuumScorecardVerdict::Fail;
            return;
        }
    };

    let actual_sha256 = Sha256Digest::of(&bytes).to_hex();
    row.actual_receipt_sha256 = Some(actual_sha256.clone());
    if actual_sha256 != row.receipt_sha256 {
        failures.push(format!(
            "receipt sha256 mismatch for `{}`: declared {}, actual {actual_sha256}",
            row.receipt_path, row.receipt_sha256
        ));
    }

    if row.receipt_path.ends_with(".json") {
        match serde_json::from_slice::<Value>(&bytes) {
            Ok(Value::Object(_)) => {}
            Ok(_) => failures.push(format!(
                "receipt `{}` is valid JSON but not a JSON object",
                row.receipt_path
            )),
            Err(error) => failures.push(format!(
                "receipt `{}` is not valid JSON: {error}",
                row.receipt_path
            )),
        }
    } else if std::str::from_utf8(&bytes).is_err() {
        failures.push(format!(
            "receipt `{}` is not UTF-8 Markdown text",
            row.receipt_path
        ));
    }

    for metric in &row.metrics {
        if !contains_bytes(&bytes, metric.value.as_bytes()) {
            failures.push(format!(
                "metric `{}` value `{}` does not occur verbatim in the receipt",
                metric.name, metric.value
            ));
        }
    }
    if let Some(asset_hash) = &row.asset_hash {
        if !contains_bytes(&bytes, asset_hash.as_bytes()) {
            failures.push(format!(
                "asset_hash `{asset_hash}` does not occur verbatim in the receipt"
            ));
        }
    }

    row.receipt_verified = failures.is_empty();
    row.effective_verdict = if row.receipt_verified {
        row.declared_verdict
    } else {
        ContinuumScorecardVerdict::Fail
    };
    row.integrity_failures = failures;
}

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty()
        && haystack.len() >= needle.len()
        && haystack
            .windows(needle.len())
            .any(|window| window == needle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

    struct TempRoot {
        path: PathBuf,
    }

    impl TempRoot {
        fn new(label: &str) -> Self {
            let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
            let mut path = std::env::temp_dir();
            path.push(format!(
                "foreplay-continuum-scorecard-{label}-{}-{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempRoot {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn write_receipt(root: &Path, relative: &str, bytes: &[u8]) -> String {
        let path = root.join(relative);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&path, bytes).unwrap();
        Sha256Digest::of(bytes).to_hex()
    }

    fn row_value(
        row_id: &str,
        receipt_path: &str,
        sha256: &str,
        verdict: &str,
        value: &str,
    ) -> Value {
        serde_json::json!({
            "row_id": row_id,
            "system": "Tessera",
            "claim": "synthetic receipt row for a parser test",
            "receipt_id": "synthetic-receipt",
            "receipt_path": receipt_path,
            "receipt_sha256": sha256,
            "verdict": verdict,
            "scope": "synthetic test scope",
            "host_tier": "T0",
            "host": "synthetic host",
            "hardware_accelerated": true,
            "asset": "synthetic asset",
            "baseline": "synthetic baseline",
            "uncertainty": "no CI (synthetic test)",
            "metrics": [{"name": "metric", "value": value, "gate": "synthetic gate"}],
            "limitations": ["synthetic limitation"]
        })
    }

    fn manifest_text(rows: Vec<Value>) -> String {
        serde_json::json!({
            "schema": CONTINUUM_SCORECARD_SCHEMA,
            "description": "synthetic scorecard manifest",
            "rows": rows
        })
        .to_string()
    }

    #[test]
    fn scorecard_verifies_present_receipt_and_aggregates_only_verified_pass_rows() {
        let temp = TempRoot::new("present");
        let relative = "evidence/receipt.json";
        let bytes = br#"{"schema":"synthetic","metric":"0.75"}"#;
        let sha256 = write_receipt(temp.path(), relative, bytes);
        let manifest = manifest_text(vec![row_value(
            "synthetic.present",
            relative,
            &sha256,
            "PASS",
            "0.75",
        )]);
        let manifest_path = temp.path().join(CONTINUUM_SCORECARD_MANIFEST);
        fs::create_dir_all(manifest_path.parent().unwrap()).unwrap();
        fs::write(&manifest_path, &manifest).unwrap();

        let scorecard = ContinuumScorecard::load(temp.path()).unwrap();
        assert_eq!(scorecard.rows.len(), 1);
        let row = scorecard.row("synthetic.present").unwrap();
        assert!(
            row.receipt_verified,
            "integrity failures: {:?}",
            row.integrity_failures
        );
        assert_eq!(row.effective_verdict, ContinuumScorecardVerdict::Pass);
        assert_eq!(row.actual_receipt_sha256.as_deref(), Some(sha256.as_str()));
        assert!(row.integrity_failures.is_empty());
        assert_eq!(
            scorecard.counts(),
            ContinuumScorecardCounts {
                pass: 1,
                fail: 0,
                not_measured: 0,
            }
        );
        assert!(scorecard.all_pass());
        let markdown = scorecard.to_markdown_table();
        assert!(markdown.contains("synthetic.present"));
        assert!(markdown.contains("0.75"));
        assert!(markdown.contains("synthetic limitation"));
        assert!(markdown.contains("all_pass:** true"));
    }

    #[test]
    fn scorecard_fails_closed_on_missing_receipt_and_hash_mismatch() {
        let temp = TempRoot::new("missing");
        let relative = "evidence/present.json";
        let _sha256 = write_receipt(temp.path(), relative, br#"{"metric":"0.75"}"#);
        let zero_sha = "0".repeat(64);
        let wrong_sha = "f".repeat(64);
        let manifest = manifest_text(vec![
            row_value(
                "synthetic.missing",
                "evidence/missing.json",
                &zero_sha,
                "PASS",
                "0.75",
            ),
            row_value("synthetic.mismatch", relative, &wrong_sha, "PASS", "0.75"),
            row_value(
                "synthetic.not_measured_missing",
                "evidence/missing-2.json",
                &zero_sha,
                "NOT_MEASURED",
                "0.75",
            ),
        ]);
        let scorecard = ContinuumScorecard::parse(temp.path(), &manifest).unwrap();
        assert_eq!(scorecard.rows.len(), 3);
        for row in &scorecard.rows {
            assert!(
                !row.receipt_verified,
                "row {} should not verify",
                row.row_id
            );
            assert_eq!(row.effective_verdict, ContinuumScorecardVerdict::Fail);
            assert!(!row.integrity_failures.is_empty());
            assert!(row.actual_receipt_sha256.is_none() || row.row_id == "synthetic.mismatch");
        }
        let missing = scorecard.row("synthetic.missing").unwrap();
        assert!(missing.integrity_failures[0].contains("unreadable"));
        let mismatch = scorecard.row("synthetic.mismatch").unwrap();
        assert!(
            mismatch
                .integrity_failures
                .iter()
                .any(|failure| failure.contains("sha256 mismatch"))
        );
        assert_eq!(
            scorecard.counts(),
            ContinuumScorecardCounts {
                pass: 0,
                fail: 3,
                not_measured: 0,
            }
        );
        assert!(!scorecard.all_pass());
        assert!(scorecard.to_markdown_table().contains("FAIL (integrity)"));
    }

    #[test]
    fn scorecard_rejects_malformed_manifests_and_malformed_receipts() {
        let temp = TempRoot::new("malformed");
        assert!(ContinuumScorecard::parse(temp.path(), "{not json").is_err());

        let sha = "a".repeat(64);
        let good = row_value("synthetic.good", "evidence/r.json", &sha, "PASS", "0.75");

        let wrong_schema = serde_json::json!({
            "schema": "wrong.schema",
            "rows": [good.clone()]
        });
        assert!(ContinuumScorecard::parse(temp.path(), &wrong_schema.to_string()).is_err());

        let mut unknown_field = good.clone();
        unknown_field["extra"] = Value::Bool(true);
        assert!(
            ContinuumScorecard::parse(temp.path(), &manifest_text(vec![unknown_field])).is_err()
        );

        let bad_verdict = row_value(
            "synthetic.bad_verdict",
            "evidence/r.json",
            &sha,
            "PASSED",
            "0.75",
        );
        assert!(ContinuumScorecard::parse(temp.path(), &manifest_text(vec![bad_verdict])).is_err());

        let bad_sha = row_value(
            "synthetic.bad_sha",
            "evidence/r.json",
            "xyz",
            "PASS",
            "0.75",
        );
        assert!(ContinuumScorecard::parse(temp.path(), &manifest_text(vec![bad_sha])).is_err());

        let path_escape = row_value("synthetic.escape", "../outside.json", &sha, "PASS", "0.75");
        assert!(ContinuumScorecard::parse(temp.path(), &manifest_text(vec![path_escape])).is_err());

        let duplicate_a = row_value("synthetic.dup", "evidence/r.json", &sha, "PASS", "0.75");
        let duplicate_b = row_value("synthetic.dup", "evidence/r.json", &sha, "PASS", "0.75");
        assert!(
            ContinuumScorecard::parse(temp.path(), &manifest_text(vec![duplicate_a, duplicate_b]))
                .is_err()
        );

        let empty_rows = serde_json::json!({
            "schema": CONTINUUM_SCORECARD_SCHEMA,
            "rows": []
        });
        assert!(ContinuumScorecard::parse(temp.path(), &empty_rows.to_string()).is_err());

        let mut empty_limitations = good.clone();
        empty_limitations["limitations"] = serde_json::json!([]);
        assert!(
            ContinuumScorecard::parse(temp.path(), &manifest_text(vec![empty_limitations]))
                .is_err()
        );

        // A structurally valid receipt whose JSON is malformed is refused even
        // when the manifest's sha256 matches its bytes.
        let malformed_relative = "evidence/malformed.json";
        let malformed_sha =
            write_receipt(temp.path(), malformed_relative, br#"{"schema": "cut off"#);
        let malformed_receipt_row = row_value(
            "synthetic.malformed_receipt",
            malformed_relative,
            &malformed_sha,
            "PASS",
            "0.75",
        );
        let scorecard =
            ContinuumScorecard::parse(temp.path(), &manifest_text(vec![malformed_receipt_row]))
                .unwrap();
        let row = scorecard.row("synthetic.malformed_receipt").unwrap();
        assert!(!row.receipt_verified);
        assert_eq!(row.effective_verdict, ContinuumScorecardVerdict::Fail);
        assert!(
            row.integrity_failures
                .iter()
                .any(|failure| failure.contains("not valid JSON"))
        );

        // A valid receipt that does not contain the cited metric literal also
        // fails; the check is not just a digest lookup.
        let valid_relative = "evidence/valid.json";
        let valid_sha = write_receipt(temp.path(), valid_relative, br#"{"metric":"0.75"}"#);
        let stale_metric_row = row_value(
            "synthetic.stale_metric",
            valid_relative,
            &valid_sha,
            "PASS",
            "0.99",
        );
        let scorecard =
            ContinuumScorecard::parse(temp.path(), &manifest_text(vec![stale_metric_row])).unwrap();
        let row = scorecard.row("synthetic.stale_metric").unwrap();
        assert!(!row.receipt_verified);
        assert_eq!(row.effective_verdict, ContinuumScorecardVerdict::Fail);
        assert!(
            row.integrity_failures
                .iter()
                .any(|failure| failure.contains("does not occur verbatim"))
        );
    }

    #[test]
    fn repository_scorecard_rows_are_pinned_and_do_not_pass_vacuously() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let scorecard = ContinuumScorecard::load(&repo_root)
            .expect("docs/design/continuum-scorecard-v1/scorecard.json must load");
        assert_eq!(scorecard.schema, CONTINUUM_SCORECARD_SCHEMA);
        assert_eq!(scorecard.rows.len(), 14, "expected 14 persisted rows");

        let expected = [
            (
                "tessera.t01_closure",
                ContinuumScorecardVerdict::NotMeasured,
            ),
            ("tessera.ta_gate_capture", ContinuumScorecardVerdict::Pass),
            (
                "tessera.gpu_hierarchy_sweep",
                ContinuumScorecardVerdict::Pass,
            ),
            (
                "tessera.perf_comparison",
                ContinuumScorecardVerdict::NotMeasured,
            ),
            (
                "continuum.c02_closure",
                ContinuumScorecardVerdict::NotMeasured,
            ),
            (
                "continuum.indirect_scale_100k",
                ContinuumScorecardVerdict::Pass,
            ),
            (
                "continuum.production_producer",
                ContinuumScorecardVerdict::Pass,
            ),
            (
                "continuum.gpu_timing_100k",
                ContinuumScorecardVerdict::NotMeasured,
            ),
            (
                "continuum.subemitter_cascade",
                ContinuumScorecardVerdict::Pass,
            ),
            (
                "matsynth.normal_gate_area_weighted",
                ContinuumScorecardVerdict::Pass,
            ),
            (
                "matsynth.normal_gate_uv_uniform",
                ContinuumScorecardVerdict::Fail,
            ),
            (
                "matsynth.t3_dense_truth",
                ContinuumScorecardVerdict::NotMeasured,
            ),
            (
                "matsynth.mip_tail_engine_proof",
                ContinuumScorecardVerdict::Pass,
            ),
            ("matsynth.engine_proof", ContinuumScorecardVerdict::Pass),
        ];
        for (row_id, verdict) in expected {
            let row = scorecard
                .row(row_id)
                .unwrap_or_else(|| panic!("missing persisted row `{row_id}`"));
            assert_eq!(
                row.declared_verdict, verdict,
                "declared verdict for {row_id}"
            );
            assert_eq!(
                row.effective_verdict, verdict,
                "effective verdict for {row_id}"
            );
            assert!(
                row.receipt_verified,
                "receipt for {row_id} failed integrity: {:?}",
                row.integrity_failures
            );
            assert_eq!(
                row.actual_receipt_sha256.as_deref(),
                Some(row.receipt_sha256.as_str()),
                "actual digest for {row_id}"
            );
            assert!(!row.host_tier.is_empty());
            assert!(!row.metrics.is_empty());
            assert!(
                !row.limitations.is_empty(),
                "explicit limitations for {row_id}"
            );
            assert!(
                !row.uncertainty.is_empty(),
                "CI/uncertainty statement for {row_id}"
            );
            assert!(row.receipt_path.starts_with("docs/design/"));
            assert!(row.receipt_path.ends_with(".json"));
        }

        assert_eq!(
            scorecard.counts(),
            ContinuumScorecardCounts {
                pass: 8,
                fail: 1,
                not_measured: 5,
            }
        );
        assert!(
            !scorecard.all_pass(),
            "NOT_MEASURED/FAIL rows must keep the aggregate from passing"
        );

        for system in ["Tessera", "Continuum", "MatSynth"] {
            assert!(
                scorecard.rows.iter().any(|row| row.system == system
                    && row.effective_verdict == ContinuumScorecardVerdict::NotMeasured),
                "{system} must have an explicit NOT_MEASURED row"
            );
        }

        let markdown = scorecard.to_markdown_table();
        assert!(markdown.contains("8 PASS, 1 FAIL, 5 NOT_MEASURED"));
        assert!(markdown.contains("**all_pass:** false"));
        for row_id in [
            "tessera.t01_closure",
            "tessera.ta_gate_capture",
            "continuum.gpu_timing_100k",
            "matsynth.normal_gate_uv_uniform",
            "matsynth.t3_dense_truth",
        ] {
            assert!(markdown.contains(row_id), "markdown dump missing {row_id}");
        }
    }
}
