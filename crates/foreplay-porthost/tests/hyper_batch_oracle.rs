// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]
//! Integration tests for `foreplay_porthost::hyper_batch_oracle` and the
//! `hyper_oracle_diff` CLI binary.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use foreplay_ir::oracle_trace::{OracleFrame, OracleTolerance, OracleTrace};
use foreplay_porthost::hyper_batch_oracle::{
    BatchDiffTolerance, BatchOracleError, HYPER_BATCH_ORACLE_SCHEMA_VERSION,
    HyperBatchOracleReport, TraceComparisonStatus, compare_trace_directories, compare_trace_maps,
    summarize_parity_coverage_readonly, validate_report_output_path,
};

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("foreplay_hyper_batch_oracle_{label}_{pid}_{id}"));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn make_sample_trace(sheet_id: &str, seed: u64) -> OracleTrace {
    let mut trace = OracleTrace::new(sheet_id, 120, seed);
    for tick in 0..4_u64 {
        let mut frame = OracleFrame::new(tick, 0xA000 + tick * 31 + seed)
            .with_scalar("pos_x", 1.0 + (tick as f64) * 0.5)
            .with_scalar("vel_z", if tick == 0 { -0.0 } else { -2.25 * (tick as f64) })
            .with_counter("ammo", 30 - tick as i64)
            .with_tag("grounded");
        if tick == 2 {
            frame = frame.with_tag("ads").with_event("shot_fired");
        }
        trace.push_frame(frame);
    }
    trace
}

fn write_trace(root: &Path, rel: &str, trace: &OracleTrace) {
    let full = root.join(rel);
    if let Some(parent) = full.parent() {
        fs::create_dir_all(parent).expect("create parent dirs");
    }
    let json = trace.to_json_canonical().expect("serialize canonical trace");
    fs::write(&full, json).expect("write trace file");
}

#[test]
fn in_memory_compare_trace_maps_covers_all_five_statuses_and_determinism() {
    let fps_trace = make_sample_trace("sheet_6_hyper_fps", 7);
    let combat_expected = make_sample_trace("sheet_7_combat_system", 11);

    // 1-ULP scalar divergence on tick 2.
    let mut combat_actual = combat_expected.clone();
    let orig = combat_actual.frames[2].scalars["pos_x"];
    let one_ulp = f64::from_bits(orig.to_bits() + 1);
    combat_actual.frames[2]
        .scalars
        .insert("pos_x".to_string(), one_ulp);

    let defense_expected = make_sample_trace("sheet_8_defense_system", 13);
    let extra_actual = make_sample_trace("sheet_9_attachment_system", 17);

    let mut expected: BTreeMap<String, Result<OracleTrace, String>> = BTreeMap::new();
    expected.insert("domain_1/sheet_6_hyper_fps.json".to_string(), Ok(fps_trace.clone()));
    expected.insert(
        "domain_2/sheet_7_combat_system.json".to_string(),
        Ok(combat_expected.clone()),
    );
    expected.insert(
        "domain_2/sheet_8_defense_system.json".to_string(),
        Ok(defense_expected.clone()),
    );
    expected.insert(
        "domain_3/sheet_10_narrative.json".to_string(),
        Err("unexpected EOF at byte 12".to_string()),
    );

    let mut actual: BTreeMap<String, Result<OracleTrace, String>> = BTreeMap::new();
    actual.insert("domain_1/sheet_6_hyper_fps.json".to_string(), Ok(fps_trace.clone()));
    actual.insert(
        "domain_2/sheet_7_combat_system.json".to_string(),
        Ok(combat_actual.clone()),
    );
    actual.insert(
        "domain_2/sheet_9_attachment_system.json".to_string(),
        Ok(extra_actual.clone()),
    );

    // Default exact 0-ULP tolerance catches the 1-ULP difference.
    let report_a = compare_trace_maps(&expected, &actual, &BatchDiffTolerance::default());
    let report_b = compare_trace_maps(&expected, &actual, &OracleTolerance::EXACT);

    assert_eq!(report_a, report_b);
    assert_eq!(report_a.schema_version, HYPER_BATCH_ORACLE_SCHEMA_VERSION);
    assert_eq!(report_a.expected_count, 4);
    assert_eq!(report_a.actual_count, 3);
    assert_eq!(report_a.passed, 1);
    assert_eq!(report_a.diverged, 1);
    assert_eq!(report_a.missing_actual, 1);
    assert_eq!(report_a.extra_actual, 1);
    assert_eq!(report_a.parse_errors, 1);
    assert!(!report_a.all_passed());
    assert_eq!(report_a.parity_candidates, vec!["sheet_6_hyper_fps".to_string()]);
    assert_eq!(report_a.report_digest, report_a.compute_report_digest());
    assert_eq!(
        report_a.to_canonical_json().expect("json a"),
        report_b.to_canonical_json().expect("json b")
    );

    let by_path: BTreeMap<&str, _> = report_a
        .entries
        .iter()
        .map(|e| (e.relative_path.as_str(), e))
        .collect();

    let e_pass = by_path["domain_1/sheet_6_hyper_fps.json"];
    assert_eq!(e_pass.status, TraceComparisonStatus::Passed);
    assert_eq!(e_pass.expected_digest, Some(fps_trace.trace_digest()));
    assert_eq!(e_pass.actual_digest, Some(fps_trace.trace_digest()));
    assert_eq!(e_pass.divergence_count, 0);
    assert!(e_pass.first_divergence.is_none());

    let e_div = by_path["domain_2/sheet_7_combat_system.json"];
    assert_eq!(e_div.status, TraceComparisonStatus::Diverged);
    assert_eq!(e_div.divergence_count, 1);
    let first_div = e_div
        .first_divergence
        .as_deref()
        .expect("must capture first divergence");
    assert!(first_div.contains("tick 2"));
    assert!(first_div.contains("scalars.pos_x"));

    let e_miss = by_path["domain_2/sheet_8_defense_system.json"];
    assert_eq!(e_miss.status, TraceComparisonStatus::MissingActual);
    assert_eq!(e_miss.expected_digest, Some(defense_expected.trace_digest()));
    assert!(e_miss.actual_digest.is_none());

    let e_extra = by_path["domain_2/sheet_9_attachment_system.json"];
    assert_eq!(e_extra.status, TraceComparisonStatus::ExtraActual);
    assert!(e_extra.expected_digest.is_none());
    assert_eq!(e_extra.actual_digest, Some(extra_actual.trace_digest()));

    let e_parse = by_path["domain_3/sheet_10_narrative.json"];
    assert_eq!(e_parse.status, TraceComparisonStatus::ParseError);
    assert_eq!(e_parse.sheet_id, "sheet_10_narrative");
    assert!(
        e_parse
            .error
            .as_deref()
            .is_some_and(|m| m.contains("unexpected EOF"))
    );

    // Relative tolerance absorbs the 1-ULP delta cleanly.
    let rel_tol = BatchDiffTolerance::new(0.0, 1e-12);
    let rel_report = compare_trace_maps(&expected, &actual, &rel_tol);
    assert_eq!(rel_report.passed, 2);
    assert_eq!(rel_report.diverged, 0);
    assert_eq!(
        rel_report.parity_candidates,
        vec![
            "sheet_6_hyper_fps".to_string(),
            "sheet_7_combat_system".to_string(),
        ]
    );
}

#[test]
fn directory_comparison_covers_all_statuses_ignores_non_json_and_outside_symlinks() {
    let tmp = TempDirGuard::new("dir_all_statuses");
    let expected_dir = tmp.path().join("expected");
    let actual_dir = tmp.path().join("actual");
    let outside_dir = tmp.path().join("outside");
    fs::create_dir_all(&expected_dir).unwrap();
    fs::create_dir_all(&actual_dir).unwrap();
    fs::create_dir_all(&outside_dir).unwrap();

    // 1. Passed trace (nested directory).
    let fps = make_sample_trace("sheet_6_hyper_fps", 42);
    write_trace(&expected_dir, "fps/sheet_6_hyper_fps.json", &fps);
    write_trace(&actual_dir, "fps/sheet_6_hyper_fps.json", &fps);

    // 2. Diverged trace (counter + scalar mismatch).
    let combat_exp = make_sample_trace("sheet_7_combat_system", 43);
    let mut combat_act = combat_exp.clone();
    combat_act.frames[1].counters.insert("ammo".to_string(), 999);
    combat_act.frames[1].state_digest ^= 0x1;
    write_trace(&expected_dir, "combat/sheet_7_combat_system.json", &combat_exp);
    write_trace(&actual_dir, "combat/sheet_7_combat_system.json", &combat_act);

    // 3. MissingActual trace.
    let defense = make_sample_trace("sheet_8_defense_system", 44);
    write_trace(&expected_dir, "sheet_8_defense_system.json", &defense);

    // 4. ExtraActual trace.
    let attach = make_sample_trace("sheet_9_attachment_system", 45);
    write_trace(&actual_dir, "sheet_9_attachment_system.json", &attach);

    // 5. Malformed JSON -> ParseError without crashing remaining files.
    fs::write(expected_dir.join("broken_trace.json"), "{ not valid json").unwrap();
    fs::write(actual_dir.join("broken_trace.json"), "{ also broken").unwrap();

    // Non-.json files must be cleanly ignored.
    fs::write(expected_dir.join("README.md"), "ignore me").unwrap();
    fs::write(actual_dir.join("notes.txt"), "ignore me too").unwrap();

    // Symlink pointing outside expected_dir must be cleanly ignored.
    let outside_trace = make_sample_trace("sheet_outside_escape", 99);
    write_trace(&outside_dir, "escape.json", &outside_trace);
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(
            outside_dir.join("escape.json"),
            expected_dir.join("symlink_outside.json"),
        )
        .unwrap();
    }

    let report_1 = compare_trace_directories(&expected_dir, &actual_dir, &BatchDiffTolerance::EXACT)
        .expect("directory diff should succeed");
    let report_2 = compare_trace_directories(&expected_dir, &actual_dir, &BatchDiffTolerance::EXACT)
        .expect("repeat directory diff should succeed");

    assert_eq!(report_1, report_2);
    assert_eq!(report_1.report_digest, report_2.report_digest);
    assert_eq!(
        report_1.to_canonical_json().unwrap(),
        report_2.to_canonical_json().unwrap()
    );

    assert_eq!(report_1.expected_count, 4);
    assert_eq!(report_1.actual_count, 4);
    assert_eq!(report_1.passed, 1);
    assert_eq!(report_1.diverged, 1);
    assert_eq!(report_1.missing_actual, 1);
    assert_eq!(report_1.extra_actual, 1);
    assert_eq!(report_1.parse_errors, 1);
    assert!(!report_1.all_passed());
    assert_eq!(report_1.parity_candidates, vec!["sheet_6_hyper_fps".to_string()]);
    assert!(
        report_1
            .entries
            .iter()
            .all(|e| !e.relative_path.contains("symlink_outside")
                && !e.relative_path.contains("README")
                && !e.relative_path.contains("notes"))
    );
}

#[test]
fn readonly_guarantee_leaves_traces_and_parity_json_untouched() {
    let tmp = TempDirGuard::new("readonly_parity");
    let expected_dir = tmp.path().join("expected");
    let actual_dir = tmp.path().join("actual");
    fs::create_dir_all(&expected_dir).unwrap();
    fs::create_dir_all(&actual_dir).unwrap();

    let fps = make_sample_trace("sheet_6_hyper_fps", 101);
    let combat = make_sample_trace("sheet_7_combat_system", 102);
    write_trace(&expected_dir, "sheet_6_hyper_fps.json", &fps);
    write_trace(&actual_dir, "sheet_6_hyper_fps.json", &fps);
    write_trace(&expected_dir, "sheet_7_combat_system.json", &combat);
    write_trace(&actual_dir, "sheet_7_combat_system.json", &combat);

    let mock_parity_path = tmp.path().join("parity.json");
    let mock_parity_bytes = br#"{
  "schema": "foreplay.hyper_benchmark/2",
  "rows": [
    { "id": 1, "name": "Locomotion", "status": "partial" },
    { "id": 3, "name": "HyperFPS", "status": "partial" },
    { "id": 12, "name": "CombatSystem", "status": "partial" },
    { "id": 13, "name": "DefenseSystem", "status": "partial" }
  ]
}
"#;
    fs::write(&mock_parity_path, mock_parity_bytes).unwrap();

    let exp_file = expected_dir.join("sheet_6_hyper_fps.json");
    let act_file = actual_dir.join("sheet_6_hyper_fps.json");
    let exp_before_bytes = fs::read(&exp_file).unwrap();
    let act_before_bytes = fs::read(&act_file).unwrap();
    let exp_before_mtime = fs::metadata(&exp_file).unwrap().modified().unwrap();
    let act_before_mtime = fs::metadata(&act_file).unwrap().modified().unwrap();
    let parity_before_mtime = fs::metadata(&mock_parity_path).unwrap().modified().unwrap();

    let report = compare_trace_directories(&expected_dir, &actual_dir, &BatchDiffTolerance::EXACT)
        .expect("compare passing dirs");
    assert!(report.all_passed());
    assert_eq!(report.passed, 2);

    let coverage = summarize_parity_coverage_readonly(&mock_parity_path, &report)
        .expect("read-only parity summary");
    assert_eq!(coverage.total_rows, 4);
    assert_eq!(coverage.matched_passed, 2);
    assert_eq!(coverage.waiting_for_recordings, 2);
    assert_eq!(
        coverage.matched_rows,
        vec!["CombatSystem".to_string(), "HyperFPS".to_string()]
    );
    assert_eq!(
        coverage.waiting_rows,
        vec!["DefenseSystem".to_string(), "Locomotion".to_string()]
    );
    assert!(coverage.unmatched_passed_candidates.is_empty());

    // Confirm zero mutation on all input files and mock parity.json.
    assert_eq!(fs::read(&exp_file).unwrap(), exp_before_bytes);
    assert_eq!(fs::read(&act_file).unwrap(), act_before_bytes);
    assert_eq!(fs::read(&mock_parity_path).unwrap(), mock_parity_bytes);
    assert_eq!(
        fs::metadata(&exp_file).unwrap().modified().unwrap(),
        exp_before_mtime
    );
    assert_eq!(
        fs::metadata(&act_file).unwrap().modified().unwrap(),
        act_before_mtime
    );
    assert_eq!(
        fs::metadata(&mock_parity_path).unwrap().modified().unwrap(),
        parity_before_mtime
    );

    // Direct API guard also refuses parity.json as output path.
    assert!(matches!(
        validate_report_output_path(&mock_parity_path, Some(&mock_parity_path)),
        Err(BatchOracleError::ForbiddenOutputPath { .. })
    ));
}

#[test]
fn cli_binary_exit_codes_json_out_and_parity_json_refusal() {
    let bin = env!("CARGO_BIN_EXE_hyper_oracle_diff");
    let tmp = TempDirGuard::new("cli_e2e");

    let pass_expected = tmp.path().join("pass_expected");
    let pass_actual = tmp.path().join("pass_actual");
    let fail_actual = tmp.path().join("fail_actual");
    fs::create_dir_all(&pass_expected).unwrap();
    fs::create_dir_all(&pass_actual).unwrap();
    fs::create_dir_all(&fail_actual).unwrap();

    let fps = make_sample_trace("sheet_6_hyper_fps", 500);
    write_trace(&pass_expected, "sheet_6_hyper_fps.json", &fps);
    write_trace(&pass_actual, "sheet_6_hyper_fps.json", &fps);

    // Divergent actual trace for exit code 1 test.
    let mut fps_bad = fps.clone();
    fps_bad.frames[0].scalars.insert("pos_x".to_string(), 99.5);
    write_trace(&fail_actual, "sheet_6_hyper_fps.json", &fps_bad);

    let mock_parity = tmp.path().join("parity.json");
    let mock_parity_contents = r#"{"rows":[{"id":3,"name":"HyperFPS","status":"partial"}]}"#;
    fs::write(&mock_parity, mock_parity_contents).unwrap();
    let report_out = tmp.path().join("batch_report.json");

    // 1. Passing run -> exit 0, writes --json-out, --json stdout parses to identical report.
    let out_pass = Command::new(bin)
        .args([
            "--expected",
            pass_expected.to_str().unwrap(),
            "--actual",
            pass_actual.to_str().unwrap(),
            "--parity-json",
            mock_parity.to_str().unwrap(),
            "--json",
            "--json-out",
            report_out.to_str().unwrap(),
        ])
        .output()
        .expect("spawn hyper_oracle_diff pass");

    assert_eq!(
        out_pass.status.code(),
        Some(0),
        "expected exit 0, stderr={}",
        String::from_utf8_lossy(&out_pass.stderr)
    );
    let stdout_report: HyperBatchOracleReport =
        serde_json::from_slice(&out_pass.stdout).expect("parse stdout JSON report");
    let file_report: HyperBatchOracleReport =
        serde_json::from_str(&fs::read_to_string(&report_out).unwrap())
            .expect("parse --json-out report");
    assert_eq!(stdout_report, file_report);
    assert!(stdout_report.all_passed());
    assert_eq!(stdout_report.passed, 1);

    // 2. Divergent run -> exit 1.
    let out_fail = Command::new(bin)
        .args([
            "--expected",
            pass_expected.to_str().unwrap(),
            "--actual",
            fail_actual.to_str().unwrap(),
        ])
        .output()
        .expect("spawn hyper_oracle_diff fail");

    assert_eq!(
        out_fail.status.code(),
        Some(1),
        "expected exit 1, stdout={}, stderr={}",
        String::from_utf8_lossy(&out_fail.stdout),
        String::from_utf8_lossy(&out_fail.stderr)
    );
    let fail_stdout = String::from_utf8_lossy(&out_fail.stdout);
    assert!(fail_stdout.contains("FAIL"));
    assert!(fail_stdout.contains("diverged"));

    // 3. Refusing `--json-out` pointing to `parity.json` -> exit 2 and file unchanged.
    let out_refuse = Command::new(bin)
        .args([
            "--expected",
            pass_expected.to_str().unwrap(),
            "--actual",
            pass_actual.to_str().unwrap(),
            "--json-out",
            mock_parity.to_str().unwrap(),
        ])
        .output()
        .expect("spawn hyper_oracle_diff refuse parity.json");

    assert_eq!(
        out_refuse.status.code(),
        Some(2),
        "expected exit 2 when --json-out points to parity.json"
    );
    assert_eq!(
        fs::read_to_string(&mock_parity).unwrap(),
        mock_parity_contents,
        "parity.json must remain byte-for-byte untouched"
    );

    // 4. MissingActual dir pair -> exit 1.
    let missing_actual = tmp.path().join("missing_actual");
    fs::create_dir_all(&missing_actual).unwrap();
    let out_missing = Command::new(bin)
        .args([
            "--expected",
            pass_expected.to_str().unwrap(),
            "--actual",
            missing_actual.to_str().unwrap(),
        ])
        .output()
        .expect("spawn hyper_oracle_diff missing actual");
    assert_eq!(out_missing.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out_missing.stdout).contains("missing_actual"));

    // 5. Tolerance flags (--abs-tol / --rel-tol) absorb bounded scalar delta -> exit 0.
    let tol_actual = tmp.path().join("tol_actual");
    fs::create_dir_all(&tol_actual).unwrap();
    let mut fps_small_delta = fps.clone();
    fps_small_delta.frames[0].state_digest ^= 0x1;
    let base_x = fps_small_delta.frames[0].scalars["pos_x"];
    fps_small_delta.frames[0]
        .scalars
        .insert("pos_x".to_string(), base_x + 1e-6);
    write_trace(&tol_actual, "sheet_6_hyper_fps.json", &fps_small_delta);

    let out_tol = Command::new(bin)
        .args([
            "--expected",
            pass_expected.to_str().unwrap(),
            "--actual",
            tol_actual.to_str().unwrap(),
            "--abs-tol",
            "1e-5",
            "--rel-tol",
            "1e-5",
        ])
        .output()
        .expect("spawn hyper_oracle_diff with tolerance");
    assert_eq!(
        out_tol.status.code(),
        Some(0),
        "expected exit 0 under tolerance, stdout={}, stderr={}",
        String::from_utf8_lossy(&out_tol.stdout),
        String::from_utf8_lossy(&out_tol.stderr)
    );

    // 6. Symlink to parity.json is also refused by --json-out -> exit 2.
    #[cfg(unix)]
    {
        let link_to_parity = tmp.path().join("innocent_report.json");
        std::os::unix::fs::symlink(&mock_parity, &link_to_parity).unwrap();
        let out_symlink_refuse = Command::new(bin)
            .args([
                "--expected",
                pass_expected.to_str().unwrap(),
                "--actual",
                pass_actual.to_str().unwrap(),
                "--json-out",
                link_to_parity.to_str().unwrap(),
            ])
            .output()
            .expect("spawn hyper_oracle_diff refuse symlink to parity.json");
        assert_eq!(out_symlink_refuse.status.code(), Some(2));
        assert_eq!(
            fs::read_to_string(&mock_parity).unwrap(),
            mock_parity_contents
        );
    }

    // 7. Empty directories never vacuously pass -> exit 1.
    let empty_exp = tmp.path().join("empty_exp");
    let empty_act = tmp.path().join("empty_act");
    fs::create_dir_all(&empty_exp).unwrap();
    fs::create_dir_all(&empty_act).unwrap();
    let out_empty = Command::new(bin)
        .args([
            "--expected",
            empty_exp.to_str().unwrap(),
            "--actual",
            empty_act.to_str().unwrap(),
        ])
        .output()
        .expect("spawn hyper_oracle_diff empty dirs");
    assert_eq!(out_empty.status.code(), Some(1));

    // 8. Invalid CLI usage -> exit 2.
    let out_usage = Command::new(bin)
        .args(["--expected", pass_expected.to_str().unwrap()])
        .output()
        .expect("spawn hyper_oracle_diff missing --actual");
    assert_eq!(out_usage.status.code(), Some(2));
}

#[test]
fn real_repo_parity_json_readonly_cross_reference() {
    let parity_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/ports/hyper-gamedev-suite/parity.json");
    if !parity_path.exists() {
        return;
    }

    let before_len = fs::metadata(&parity_path).unwrap().len();
    let before_mtime = fs::metadata(&parity_path).unwrap().modified().unwrap();

    let mut expected = BTreeMap::new();
    let mut actual = BTreeMap::new();
    for (idx, sheet_id) in [
        "sheet_6_hyper_fps",
        "sheet_7_combat_system",
        "sheet_8_defense_system",
        "sheet_9_attachment_system",
        "sheet_10_narrative_orchestrator",
    ]
    .iter()
    .enumerate()
    {
        let trace = make_sample_trace(sheet_id, idx as u64 + 1);
        let key = format!("{sheet_id}.json");
        expected.insert(key.clone(), Ok(trace.clone()));
        actual.insert(key, Ok(trace));
    }

    let report = compare_trace_maps(&expected, &actual, &BatchDiffTolerance::EXACT);
    assert!(report.all_passed());

    let summary = summarize_parity_coverage_readonly(&parity_path, &report)
        .expect("real parity.json should parse read-only");
    assert_eq!(summary.total_rows, 93);
    assert_eq!(summary.matched_passed, 5);
    assert_eq!(summary.waiting_for_recordings, 88);
    assert!(summary.unmatched_passed_candidates.is_empty());

    assert_eq!(fs::metadata(&parity_path).unwrap().len(), before_len);
    assert_eq!(
        fs::metadata(&parity_path).unwrap().modified().unwrap(),
        before_mtime
    );
}
