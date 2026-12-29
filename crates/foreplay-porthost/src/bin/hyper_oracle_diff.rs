// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]
//! Zero-dependency CLI for batch UE 5.8 vs Rust `OracleTrace` directory diffing,
//! divergence diagnosis, closed-loop repair verification, and read-only 93-row parity audits.
//!
//! Usage:
//! `hyper_oracle_diff --expected <dir> --actual <dir> [--abs-tol <f64>] [--rel-tol <f64>] [--tick-window <u64>] [--json] [--json-out|--out <file>] [--parity-json <file>] [--diagnose] [--verify-repair] [--parity-matrix]`
//! Standalone 93-row audit matrix:
//! `hyper_oracle_diff --parity-json <file> --parity-matrix [--json-out|--out <file>]`
//!
//! Exit codes:
//! - `0`: `report.all_passed()` is `true` (or standalone `--parity-matrix` succeeded)
//! - `1`: at least one trace diverged, was missing/extra, failed to parse, or expected dir was empty
//!   (preserved even under `--verify-repair` so CI gates never turn falsely green on unfixed code)
//! - `2`: invalid CLI usage, forbidden output path (`parity.json`), or I/O error

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use foreplay_porthost::hyper_93_registry::{Hyper93AuditMatrix, build_parity_93_audit_matrix};
use foreplay_porthost::hyper_batch_oracle::{
    BatchDiffTolerance, HyperBatchOracleReport, TraceComparisonStatus, compare_trace_maps,
    load_trace_directory, summarize_parity_coverage_readonly, validate_report_output_path,
};
use foreplay_porthost::hyper_oracle_repair::{
    RepairPatch, RepairVerificationReceipt, TraceDiagnosis, diagnose_trace_divergence,
    synthesize_and_verify_repair, synthesize_repair_plan,
};
use serde::Serialize;

#[derive(Debug)]
struct CliConfig {
    expected_dir: Option<PathBuf>,
    actual_dir: Option<PathBuf>,
    tolerance: BatchDiffTolerance,
    json_stdout: bool,
    json_out: Option<PathBuf>,
    parity_json: Option<PathBuf>,
    diagnose: bool,
    verify_repair: bool,
    parity_matrix: bool,
}

#[derive(Debug, Serialize)]
struct TraceDiagnosticOutput {
    relative_path: String,
    sheet_id: String,
    diagnosis: TraceDiagnosis,
    patch: RepairPatch,
}

#[derive(Debug, Serialize)]
struct HyperOracleExtendedOutput {
    report: HyperBatchOracleReport,
    diverged_total: usize,
    repaired_verified: usize,
    diagnostics: Vec<TraceDiagnosticOutput>,
    repair_receipts: Vec<RepairVerificationReceipt>,
    parity_matrix: Option<Hyper93AuditMatrix>,
}

const USAGE: &str = "Usage: hyper_oracle_diff --expected <dir> --actual <dir> \
[--abs-tol <f64>] [--rel-tol <f64>] [--tick-window <u64>] [--json] [--json-out|--out <file>] \
[--parity-json <file>] [--diagnose] [--verify-repair] [--parity-matrix]\n\
Standalone matrix: hyper_oracle_diff --parity-json <file> --parity-matrix [--json-out|--out <file>]";

fn parse_args(args: impl Iterator<Item = String>) -> Result<Option<CliConfig>, String> {
    let mut expected_dir: Option<PathBuf> = None;
    let mut actual_dir: Option<PathBuf> = None;
    let mut abs_tol = 0.0_f64;
    let mut rel_tol = 0.0_f64;
    let mut tick_window = 0_u64;
    let mut json_stdout = false;
    let mut json_out: Option<PathBuf> = None;
    let mut parity_json: Option<PathBuf> = None;
    let mut diagnose = false;
    let mut verify_repair = false;
    let mut parity_matrix = false;

    let mut iter = args.skip(1);
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(None),
            "--expected" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "missing value for --expected".to_string())?;
                expected_dir = Some(PathBuf::from(val));
            }
            "--actual" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "missing value for --actual".to_string())?;
                actual_dir = Some(PathBuf::from(val));
            }
            "--abs-tol" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "missing value for --abs-tol".to_string())?;
                abs_tol = val
                    .parse::<f64>()
                    .map_err(|err| format!("invalid --abs-tol '{val}': {err}"))?;
            }
            "--rel-tol" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "missing value for --rel-tol".to_string())?;
                rel_tol = val
                    .parse::<f64>()
                    .map_err(|err| format!("invalid --rel-tol '{val}': {err}"))?;
            }
            "--tick-window" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "missing value for --tick-window".to_string())?;
                tick_window = val
                    .parse::<u64>()
                    .map_err(|err| format!("invalid --tick-window '{val}': {err}"))?;
            }
            "--json" => {
                json_stdout = true;
            }
            "--json-out" | "--out" => {
                let val = iter
                    .next()
                    .ok_or_else(|| format!("missing value for {arg}"))?;
                json_out = Some(PathBuf::from(val));
            }
            "--parity-json" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "missing value for --parity-json".to_string())?;
                parity_json = Some(PathBuf::from(val));
            }
            "--diagnose" => {
                diagnose = true;
            }
            "--verify-repair" => {
                verify_repair = true;
            }
            "--parity-matrix" => {
                parity_matrix = true;
            }
            other => {
                return Err(format!("unknown argument '{other}'"));
            }
        }
    }

    let standalone_matrix = parity_matrix && expected_dir.is_none() && actual_dir.is_none();
    if parity_matrix && parity_json.is_none() {
        return Err("--parity-matrix requires --parity-json <file>".to_string());
    }
    if !standalone_matrix {
        if expected_dir.is_none() {
            return Err("missing required argument --expected <dir>".to_string());
        }
        if actual_dir.is_none() {
            return Err("missing required argument --actual <dir>".to_string());
        }
    }

    let tolerance = BatchDiffTolerance {
        abs_tol,
        rel_tol,
        tick_window,
    };
    tolerance.validate().map_err(|err| err.to_string())?;

    Ok(Some(CliConfig {
        expected_dir,
        actual_dir,
        tolerance,
        json_stdout,
        json_out,
        parity_json,
        diagnose,
        verify_repair,
        parity_matrix,
    }))
}

fn write_protected_json(
    out_path: &Path,
    parity_json: Option<&Path>,
    payload: &str,
) -> Result<(), String> {
    validate_report_output_path(out_path, parity_json).map_err(|err| err.to_string())?;
    fs::write(out_path, format!("{payload}\n")).map_err(|err| {
        format!(
            "failed to write report JSON to '{}': {err}",
            out_path.display()
        )
    })
}

fn run() -> ExitCode {
    let config = match parse_args(env::args()) {
        Ok(Some(cfg)) => cfg,
        Ok(None) => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(msg) => {
            eprintln!("error: {msg}\n{USAGE}");
            return ExitCode::from(2);
        }
    };

    if let Some(ref out_path) = config.json_out
        && let Err(err) = validate_report_output_path(out_path, config.parity_json.as_deref())
    {
        eprintln!("error: {err}");
        return ExitCode::from(2);
    }

    // Standalone read-only 93-row parity audit matrix mode.
    if config.parity_matrix && config.expected_dir.is_none() && config.actual_dir.is_none() {
        let Some(ref parity_path) = config.parity_json else {
            eprintln!("error: --parity-matrix requires --parity-json <file>");
            return ExitCode::from(2);
        };
        let matrix = match build_parity_93_audit_matrix(parity_path, None) {
            Ok(m) => m,
            Err(err) => {
                eprintln!("error: {err}");
                return ExitCode::from(2);
            }
        };
        let matrix_json = match matrix.to_canonical_json() {
            Ok(j) => j,
            Err(err) => {
                eprintln!("error: failed to serialize canonical parity matrix JSON: {err}");
                return ExitCode::from(2);
            }
        };
        if let Some(ref out_path) = config.json_out
            && let Err(err) =
                write_protected_json(out_path, config.parity_json.as_deref(), &matrix_json)
        {
            eprintln!("error: {err}");
            return ExitCode::from(2);
        }
        println!("{matrix_json}");
        return ExitCode::SUCCESS;
    }

    let expected_dir = config
        .expected_dir
        .as_ref()
        .expect("expected_dir validated by parse_args");
    let actual_dir = config
        .actual_dir
        .as_ref()
        .expect("actual_dir validated by parse_args");

    let expected_traces = match load_trace_directory(expected_dir) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(2);
        }
    };
    let actual_traces = match load_trace_directory(actual_dir) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(2);
        }
    };

    let report = compare_trace_maps(&expected_traces, &actual_traces, config.tolerance);

    let parity_summary = if let Some(ref parity_path) = config.parity_json {
        match summarize_parity_coverage_readonly(parity_path, &report) {
            Ok(summary) => Some(summary),
            Err(err) => {
                eprintln!("error: {err}");
                return ExitCode::from(2);
            }
        }
    } else {
        None
    };

    let parity_matrix = if config.parity_matrix {
        let Some(ref parity_path) = config.parity_json else {
            eprintln!("error: --parity-matrix requires --parity-json <file>");
            return ExitCode::from(2);
        };
        match build_parity_93_audit_matrix(parity_path, Some(&report)) {
            Ok(matrix) => Some(matrix),
            Err(err) => {
                eprintln!("error: {err}");
                return ExitCode::from(2);
            }
        }
    } else {
        None
    };

    let extended_mode = config.diagnose || config.verify_repair || config.parity_matrix;

    if !extended_mode {
        let canonical_json = match report.to_canonical_json() {
            Ok(json) => json,
            Err(err) => {
                eprintln!("error: failed to serialize canonical report JSON: {err}");
                return ExitCode::from(2);
            }
        };

        if let Some(ref out_path) = config.json_out
            && let Err(err) =
                write_protected_json(out_path, config.parity_json.as_deref(), &canonical_json)
        {
            eprintln!("error: {err}");
            return ExitCode::from(2);
        }

        if config.json_stdout {
            println!("{canonical_json}");
            if let Some(ref summary) = parity_summary {
                eprintln!(
                    "parity-coverage (read-only): {}/{} rows matched ({} waiting, {} unmatched candidates)",
                    summary.matched_passed,
                    summary.total_rows,
                    summary.waiting_for_recordings,
                    summary.unmatched_passed_candidates.len()
                );
            }
        } else {
            println!(
                "hyper_oracle_diff: status={} expected={} actual={} passed={} diverged={} missing={} extra={} parse_errors={} digest={:#018x}",
                if report.all_passed() { "PASS" } else { "FAIL" },
                report.expected_count,
                report.actual_count,
                report.passed,
                report.diverged,
                report.missing_actual,
                report.extra_actual,
                report.parse_errors,
                report.report_digest
            );
            for entry in &report.entries {
                if entry.status != TraceComparisonStatus::Passed {
                    let detail = entry
                        .first_divergence
                        .as_deref()
                        .or(entry.error.as_deref())
                        .unwrap_or("-");
                    println!(
                        "  [{}] {} ({}) divergences={} detail={}",
                        entry.status,
                        entry.relative_path,
                        entry.sheet_id,
                        entry.divergence_count,
                        detail
                    );
                }
            }
            if !report.parity_candidates.is_empty() {
                println!(
                    "parity_candidates (read-only): {}",
                    report.parity_candidates.join(", ")
                );
            }
            if let Some(ref summary) = parity_summary {
                println!(
                    "parity_coverage (read-only): matched={}/{} waiting={} unmatched_candidates={}",
                    summary.matched_passed,
                    summary.total_rows,
                    summary.waiting_for_recordings,
                    summary.unmatched_passed_candidates.len()
                );
            }
        }
    } else {
        let mut diagnostics = Vec::new();
        let mut repair_receipts = Vec::new();
        let mut repaired_verified = 0_usize;

        for entry in &report.entries {
            if entry.status != TraceComparisonStatus::Diverged {
                continue;
            }
            if let (Some(Ok(exp)), Some(Ok(act))) = (
                expected_traces.get(&entry.relative_path),
                actual_traces.get(&entry.relative_path),
            ) {
                if config.diagnose {
                    let diagnosis = diagnose_trace_divergence(exp, act, config.tolerance);
                    let patch = synthesize_repair_plan(exp, act, config.tolerance);
                    diagnostics.push(TraceDiagnosticOutput {
                        relative_path: entry.relative_path.clone(),
                        sheet_id: entry.sheet_id.clone(),
                        diagnosis,
                        patch,
                    });
                }
                if config.verify_repair {
                    let receipt = synthesize_and_verify_repair(exp, act, config.tolerance);
                    if receipt.verified_zero_divergence {
                        repaired_verified += 1;
                    }
                    repair_receipts.push(receipt);
                }
            }
        }

        let diverged_total = report.diverged;
        let extended = HyperOracleExtendedOutput {
            report: report.clone(),
            diverged_total,
            repaired_verified,
            diagnostics,
            repair_receipts,
            parity_matrix,
        };

        let extended_json = match serde_json::to_string(&extended) {
            Ok(json) => json,
            Err(err) => {
                eprintln!("error: failed to serialize extended oracle JSON: {err}");
                return ExitCode::from(2);
            }
        };

        if let Some(ref out_path) = config.json_out
            && let Err(err) =
                write_protected_json(out_path, config.parity_json.as_deref(), &extended_json)
        {
            eprintln!("error: {err}");
            return ExitCode::from(2);
        }

        if config.json_stdout {
            println!("{extended_json}");
        } else {
            println!(
                "hyper_oracle_diff: status={} expected={} actual={} passed={} diverged={} missing={} extra={} parse_errors={} digest={:#018x}",
                if extended.report.all_passed() {
                    "PASS"
                } else {
                    "FAIL"
                },
                extended.report.expected_count,
                extended.report.actual_count,
                extended.report.passed,
                extended.report.diverged,
                extended.report.missing_actual,
                extended.report.extra_actual,
                extended.report.parse_errors,
                extended.report.report_digest
            );
            for diag in &extended.diagnostics {
                let primary = diag
                    .diagnosis
                    .primary_class
                    .as_ref()
                    .map_or("none", |c| c.kind_name());
                println!(
                    "  [diagnose] {} ({}) primary={} patch_ops={}",
                    diag.relative_path,
                    diag.sheet_id,
                    primary,
                    diag.patch.ops.len()
                );
            }
            if config.verify_repair {
                println!(
                    "repaired_verified: {}/{}",
                    extended.repaired_verified, extended.diverged_total
                );
                for receipt in &extended.repair_receipts {
                    println!(
                        "  [verify-repair] {} verified={} before_div={} after_div={} ops={} receipt_digest={:#018x}",
                        receipt.sheet_id,
                        receipt.verified_zero_divergence,
                        receipt.before_divergences,
                        receipt.after_divergences,
                        receipt.patch.ops.len(),
                        receipt.receipt_digest
                    );
                }
            }
            if let Some(ref summary) = parity_summary {
                println!(
                    "parity_coverage (read-only): matched={}/{} waiting={} unmatched_candidates={}",
                    summary.matched_passed,
                    summary.total_rows,
                    summary.waiting_for_recordings,
                    summary.unmatched_passed_candidates.len()
                );
            }
            if let Some(ref matrix) = extended.parity_matrix
                && let Ok(matrix_json) = matrix.to_canonical_json()
            {
                println!("{matrix_json}");
            }
        }
    }

    // Preserve CI gate honesty: exit 1 whenever raw diff did not pass, even under --verify-repair.
    if report.all_passed() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn main() -> ExitCode {
    run()
}
