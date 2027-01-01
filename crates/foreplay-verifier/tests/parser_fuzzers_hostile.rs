// SPDX-License-Identifier: GPL-3.0-only

use std::time::{Duration, Instant};

use foreplay_ir::NodeId;
use foreplay_ir::fscn::{parse_fscn, parse_ir_value};
use foreplay_porthost::tscn::parse_tscn_to_ir;
use foreplay_threejs::transpile_gdscript_to_ts;
use foreplay_verifier::parser_fuzzers::{
    generate_pathological_exploit_strings, verify_fscn_hostile_suite,
    verify_gdscript_hostile_suite, verify_gdscript_vm_hostile_and_differential_suite,
    verify_threejs_hostile_suite, verify_ts_eval_hostile_and_differential_suite,
    verify_tscn_hostile_suite,
};

#[test]
fn hostile_parser_and_vm_differential_suites_zero_panics_bounded_time() {
    let corpus = generate_pathological_exploit_strings();
    assert!(
        corpus.len() >= 40,
        "expected expanded pathological exploit corpus, got {} entries",
        corpus.len()
    );

    let start = Instant::now();
    let suites = [
        verify_fscn_hostile_suite(),
        verify_tscn_hostile_suite(),
        verify_gdscript_hostile_suite(),
        verify_gdscript_vm_hostile_and_differential_suite(),
        verify_ts_eval_hostile_and_differential_suite(),
        verify_threejs_hostile_suite(),
    ];
    let elapsed = start.elapsed();

    for receipt in &suites {
        assert!(
            receipt.invariants_held,
            "hostile verifier suite '{}' failed invariants!",
            receipt.suite_name
        );
        assert!(
            receipt.cases_executed > 0,
            "hostile verifier suite '{}' executed 0 cases!",
            receipt.suite_name
        );
    }

    assert!(
        elapsed < Duration::from_secs(30),
        "hostile parser/VM fuzz suites exceeded bounded execution window: {elapsed:?}"
    );
}

/// Red-team regression gate for P0 stack overflow in `foreplay-ir/src/fscn.rs:277`
/// (`parse_ir_value_cursor` unbounded recursion on 1,024-deep `[[[...]]]`).
#[test]
#[ignore = "P0 stack overflow on origin/master (foreplay-ir/src/fscn.rs:277); un-ignore once Wave 12A ir-fscn-moonshot (MAX_DEPTH=128) merges"]
fn fscn_parse_ir_value_1024_deep_nesting_must_not_stack_overflow() {
    let deep_array = format!("{}{}{}", "[".repeat(1024), "1", "]".repeat(1024));
    assert!(parse_ir_value(&deep_array).is_err());

    let doc = format!(
        "[foreplay_scene name=\"Deep\" format=1]\n[node id=\"1:1\" name=\"R\" type=\"Node3D\"]\nv = {deep_array}\n"
    );
    assert!(parse_fscn(&doc).is_err());
}

/// Red-team regression gate for P0 UTF-8 char-boundary panic & string-literal corruption in
/// `foreplay-threejs/src/transpiler.rs:356` (`replace_word` byte-indexing `text[i..]`).
#[test]
#[ignore = "P0 UTF-8 panic on origin/master (foreplay-threejs/src/transpiler.rs:356); un-ignore once Wave 12A threejs-kintsugi merges"]
fn threejs_transpiler_multibyte_utf8_and_string_literals_must_not_panic() {
    let node_id = NodeId::new(31, 1).expect("valid non-zero NodeId");
    let utf8_gd = r##"
extends Node3D
var title: String = "héllo 日本語 🎮🚀"
var tint: String = "#ff00ff"
var myself: int = 1

func _process(delta: float) -> void:
    var tag = "and or self Vector3(1, 2, 3) #ff00ff héllo 日本語 🎮🚀"
    myself = myself + 1 # comment with 日本語 🚀
    if myself > 0 and true:
        self.title = tag
"##;
    let ts = transpile_gdscript_to_ts(utf8_gd, "Utf8Node", node_id, &[]).expect("valid UTF-8 gd");
    assert!(ts.contains("#ff00ff"));
    assert!(ts.contains("héllo"));
    assert!(ts.contains("日本語"));
    assert!(ts.contains("🎮🚀"));
    assert!(!ts.contains("mythis"));
}

/// Red-team regression gate for P0 unbounded recursion in `foreplay-porthost/src/tscn.rs:849`
/// (`parse_godot_value` array recursion with no depth limit).
#[test]
#[ignore = "P0 unbounded recursion on origin/master (foreplay-porthost/src/tscn.rs:849 parse_godot_value); needs MAX_PARSE_DEPTH guard"]
fn tscn_parse_godot_value_1024_deep_array_must_not_stack_overflow() {
    let deep_array = format!("{}{}{}", "[".repeat(1024), "1", "]".repeat(1024));
    let tscn = format!(
        "[gd_scene format=3]\n[node name=\"Root\" type=\"Node3D\"]\nprop = {deep_array}\n"
    );
    let _ = parse_tscn_to_ir(&tscn);
}
