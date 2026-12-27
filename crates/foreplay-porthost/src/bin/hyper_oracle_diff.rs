// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]
//! Zero-dependency CLI for batch UE 5.8 vs Rust `OracleTrace` directory diffing.
//!
//! Usage:
//! `hyper_oracle_diff --expected <dir> --actual <dir> [--abs-tol <f64>] [--rel-tol <f64>] [--tick-window <u64>] [--json] [--json-out <file>] [--parity-json <file>]`
//!
//! Exit codes:
//! - `0`: `report.all_passed()` is `true`
//! - `1`: at least one trace diverged, was missing/extra, failed to parse, or expected dir was empty
//! - `2`: invalid CLI usage, forbidden output path (`parity.json`), or I/O error

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use foreplay_porthost::hyper_batch_oracle::{
    BatchDiffTolerance, TraceComparisonStatus, compare_trace_directories,
    summarize_parity_coverage_readonly, validate_report_output_path,
};

#[derive(Debug)]
struct CliConfig {
    expected_dir: PathBuf,
    actual_dir: PathBuf,
    tolerance: BatchDiffTolerance,
    json_stdout: bool,
    json_out: Option<PathBuf>,
    parity_json: Option<PathBuf>,
}

const USAGE: &str = "Usage: hyper_oracle_diff --expected <dir> --actual <dir> \
[--abs-tol <f64>] [--rel-tol <f64>] [--tick-window <u64>] [--json] [--json-out <file>] [--parity-json <file>]";

fn parse_args(args: impl Iterator<Item = String>) -> Result<Option<CliConfig>, String> {
    let mut expected_dir: Option<PathBuf> = None;
    let mut actual_dir: Option<PathBuf> = None;
    let mut abs_tol = 0.0_f64;
    let mut rel_tol = 0.0_f64;
    let mut tick_window = 0_u64;
    let mut json_stdout = false;
    let mut json_out: Option<PathBuf> = None;
    let mut parity_json: Option<PathBuf> = None;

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
            "--json-out" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "missing value for --json-out".to_string())?;
                json_out = Some(PathBuf::from(val));
            }
            "--parity-json" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "missing value for --parity-json".to_string())?;
                parity_json = Some(PathBuf::from(val));
            }
            other => {
                return Err(format!("unknown argument '{other}'"));
            }
        }
    }

    let expected_dir =
        expected_dir.ok_or_else(|| "missing required argument --expected <dir>".to_string())?;
    let actual_dir =
        actual_dir.ok_or_else(|| "missing required argument --actual <dir>".to_string())?;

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
    }))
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

    let report = match compare_trace_directories(
        &config.expected_dir,
        &config.actual_dir,
        config.tolerance,
    ) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(2);
        }
    };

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

    let canonical_json = match report.to_canonical_json() {
        Ok(json) => json,
        Err(err) => {
            eprintln!("error: failed to serialize canonical report JSON: {err}");
            return ExitCode::from(2);
        }
    };

    if let Some(ref out_path) = config.json_out {
        if let Err(err) = validate_report_output_path(out_path, config.parity_json.as_deref()) {
            eprintln!("error: {err}");
            return ExitCode::from(2);
        }
        if let Err(err) = fs::write(out_path, format!("{canonical_json}\n")) {
            eprintln!(
                "error: failed to write report JSON to '{}': {err}",
                out_path.display()
            );
            return ExitCode::from(2);
        }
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
            println!("parity_candidates (read-only): {}", report.parity_candidates.join(", "));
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

    if report.all_passed() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn main() -> ExitCode {
    run()
}
