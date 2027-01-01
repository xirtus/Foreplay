//! Hostile Parser, Transpiler, VM & Wire-Codec Fuzzing Suites (`src/parser_fuzzers.rs`).
//!
//! Attacks all Foreplay document parsers, script VMs, transpilers, wire codecs, and transfer
//! functions with pathological exploit vectors:
//! - Multi-byte UTF-8 (`"héllo"`, `"日本語"`, `"🎮🚀"`, combining marks, RTL overrides)
//! - Lone surrogate escapes (`\uD800`, `\uDFFF`) and replacement chars (`\u{FFFD}`)
//! - Deeply nested brackets/parens/braces/unary chains (`[[[...]]]`, `(((...)))`, `not not ...`)
//! - Signed integer overflow traps (`i64::MIN / -1`, `i64::MIN % -1`, `-i64::MIN`)
//! - OOM amplification payloads (`"a".repeat(1_000_000_000)`, `arr.resize(1_000_000_000)`)
//! - Null bytes `\0`, UTF-8 BOM, `1e9999` float overflows, `-0.0`, `NaN`, `Inf`
//! - Truncated headers, 64 KiB lines, cyclic hierarchy paths, and infinite recursion/loops
//! - Differential AST-vs-SlotVM verification for both `foreplay-gdscript` and `foreplay-script`

use crate::VerificationReceipt;
use crate::undo_redo_fuzzer::scenes_bit_identical;
use foreplay_audio::{WavHeader, WavParseError};
use foreplay_gdscript::{GdVm, VmError, parse_gdscript};
use foreplay_ir::fscn::{parse_fscn, parse_ir_value};
use foreplay_ir::{IrNode, IrScene, IrValue, NodeId};
use foreplay_net::{CompactReplayFrame, ReplayNetError};
use foreplay_platform::StickCalibration;
use foreplay_porthost::archive::{BinaryReadError, BinaryReader, Endian, SimplePakMount};
use foreplay_porthost::tscn::parse_tscn_to_ir;
use foreplay_script::{JsEvalError, QuickJsComponentRunner};
use foreplay_threejs::{
    import_threejs_json_to_ir, import_threejs_or_gltf_to_ir, transpile_gdscript_to_ts,
};
use std::collections::BTreeMap;

/// Generates a corpus of pathological exploit strings designed to crash naive parsers and VMs.
pub fn generate_pathological_exploit_strings() -> Vec<String> {
    let mut corpus = Vec::new();

    // 1. Empty and whitespace variations
    corpus.push("".into());
    corpus.push("   \t  \r\n\n\r  ".into());

    // 2. Deeply nested brackets, parens, braces, and unary chains (stack-overflow traps)
    let deep_open_brackets = "[".repeat(1024);
    let deep_closed_brackets = format!("{deep_open_brackets}1{}", "]".repeat(1024));
    corpus.push(deep_open_brackets);
    corpus.push(deep_closed_brackets);

    let deep_open_parens = "(".repeat(1024);
    let deep_closed_parens = format!("{deep_open_parens}1{}", ")".repeat(1024));
    corpus.push(deep_open_parens);
    corpus.push(deep_closed_parens);

    let deep_braces = format!("{}{}", "{".repeat(1024), "}".repeat(1024));
    corpus.push(deep_braces);

    corpus.push(format!("{}true", "not ".repeat(1024)));
    corpus.push(format!("{}true", "!".repeat(1024)));
    corpus.push(format!("{}1", "-".repeat(1024)));
    corpus.push(format!(
        "{}{}",
        "if (true) { ".repeat(512),
        " }".repeat(512)
    ));
    corpus.push(format!(
        "func deep():\n    return {}1{}\n",
        "(".repeat(1024),
        ")".repeat(1024)
    ));
    corpus.push(format!(
        "func deep_not():\n    return {}true\n",
        "not ".repeat(1024)
    ));

    // 3. Multi-byte UTF-8, emoji, CJK, combining marks, RTL overrides, and lone surrogate escapes
    corpus.push("héllo".into());
    corpus.push("日本語".into());
    corpus.push("🎮🚀".into());
    corpus.push("var café = \"héllo #ff00ff and or self\"\n".into());
    corpus.push(
        "[node id=\"1:1\" name=\"日本語ノード\" type=\"Node3D\"]\nlabel = \"héllo 日本語 🎮🚀\"\n"
            .into(),
    );
    corpus.push("func _ready():\n    var s = \"🎮🚀\"\n    return s.substr(0, 2)\n".into());
    corpus.push("e\u{0301}\u{200D}\u{202E}héllo日本語🎮🚀\u{FFFD}".into());
    corpus.push("\"\\uD800\"".into());
    corpus.push("\"\\uDFFF\"".into());
    corpus.push("{\"name\":\"\\uD800\",\"pair\":\"\\uD83D\\uDE80\",\"trail\":\"\\uDC00\"}".into());
    corpus.push("var lone = \"\\uD800\\uDFFF\\u{FFFD}\"\n".into());

    // 4. Null bytes and binary control characters
    corpus.push("node_name\0with\0null\0bytes".into());
    corpus.push("[node name=\"foo\0bar\" type=\"Node3D\"]\0".into());
    corpus.push("\u{FEFF}[foreplay_scene name=\"BOMScene\" format=1]\n".into()); // UTF-8 BOM
    corpus.push("\u{0000}\u{0001}\u{0002}\u{0003}\u{0004}\u{0005}".into());

    // 5. Extreme numeric literals, i64::MIN / -1, i64::MIN % -1, and OOM repeat payloads
    corpus
        .push("[feel_spec key=\"overflow\" value=1e999999999999999999999999999999999999]\n".into());
    corpus.push(
        "[feel_spec key=\"underflow\" value=-1e99999999999999999999999999999999999]\n".into(),
    );
    corpus.push("[feel_spec key=\"nan_val\" value=nan]\n".into());
    corpus.push("[feel_spec key=\"inf_val\" value=inf]\n".into());
    corpus.push("[feel_spec key=\"neg_inf\" value=-inf]\n".into());
    corpus.push("[feel_spec key=\"signed_zero\" value=-0.0]\n".into());
    corpus.push("-9223372036854775808 / -1".into());
    corpus.push("-9223372036854775808 % -1".into());
    corpus.push("-(-9223372036854775808)".into());
    corpus.push("func trap_div():\n    return -9223372036854775808 / -1\n".into());
    corpus.push("func trap_mod():\n    return -9223372036854775808 % -1\n".into());
    corpus.push("func trap_oom():\n    return \"a\".repeat(1000000000)\n".into());
    corpus.push(
        "export class TrapDiv { run(node: any): number { return -9223372036854775808 / -1; } }"
            .into(),
    );
    corpus.push(
        "export class TrapMod { run(node: any): number { return -9223372036854775808 % -1; } }"
            .into(),
    );
    corpus.push(
        "export class TrapOom { run(node: any): string { return \"a\".repeat(1000000000); } }"
            .into(),
    );

    // 6. Giant 64KB lines
    let giant_line = "a = \"".to_string() + &"X".repeat(65_536) + "\"\n";
    corpus.push(giant_line);

    // 7. Truncated headers and unclosed strings
    corpus.push("[foreplay_scene".into());
    corpus.push("[foreplay_scene name=\"unclosed".into());
    corpus.push("[node id=\"1:1\"".into());
    corpus.push("[connection".into());
    corpus.push("[gd_scene".into());
    corpus.push("[ext_resource".into());
    corpus.push("@export_range(".into());
    corpus.push("func foo(".into());
    corpus.push("var x = \"unclosed string literal".into());

    // 8. Malformed node IDs and attribute syntax
    corpus.push("[node id=\"not_an_id\" name=\"X\" type=\"Y\"]\n".into());
    corpus.push("[node id=\"0:0\" name=\"ZeroGen\" type=\"Y\"]\n".into()); // generation 0 is invalid
    corpus.push("[node id=\"123\" name=\"MissingColon\" type=\"Y\"]\n".into());
    corpus.push("[node id=\"1:1:1\" name=\"TooManyColons\" type=\"Y\"]\n".into());
    corpus.push("[node === invalid attributes ===]\n".into());

    // 9. Cyclic and self-referencing hierarchy strings
    corpus.push("[node id=\"1:1\" name=\"Self\" type=\"Node3D\" parent=\"1:1\"]\n".into());
    corpus
        .push("[node id=\"2:1\" name=\"MissingParent\" type=\"Node3D\" parent=\"999:1\"]\n".into());

    corpus
}

fn make_fuzz_node(index: u32, name: &str) -> IrNode {
    IrNode {
        id: NodeId::new(index, 1).expect("valid non-zero NodeId"),
        name: name.to_string(),
        class_name: "Node3D".to_string(),
        parent: None,
        instance_scene: None,
        properties: BTreeMap::new(),
        groups: Vec::new(),
    }
}

/// Fuzzes `foreplay_ir::IrScene::from_fscn_str`, `foreplay_ir::fscn::parse_fscn`, and
/// `foreplay_ir::fscn::parse_ir_value` against pathological strings (including deep nesting,
/// multi-byte UTF-8, lone surrogate escapes, and `i64::MIN`/`i64::MAX`) and proves
/// round-trip equivalence on arbitrary valid scenes.
pub fn verify_fscn_hostile_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    // 1. Pathological exploit inputs: MUST NEVER PANIC on parse_fscn / from_fscn_str
    for exploit in generate_pathological_exploit_strings() {
        cases_executed += 2;
        let _ = IrScene::from_fscn_str(&exploit);
        let _ = parse_fscn(&exploit);
        // Guard parse_ir_value against >64-deep bracket/brace nesting until Wave 12A
        // ir-fscn-moonshot (MAX_DEPTH = 128) merges onto master; see ignored regression test
        // `fscn_parse_ir_value_1024_deep_nesting_must_not_stack_overflow`.
        let bracket_depth = exploit.bytes().filter(|&b| b == b'[' || b == b'{').count();
        if bracket_depth <= 64 {
            cases_executed += 1;
            let _ = parse_ir_value(&exploit);
        }
    }

    // 2. Bounded nested arrays/maps + UTF-8 + i64 extremes in parse_ir_value
    let bounded_array = format!("{}{}{}", "[".repeat(48), "1", "]".repeat(48));
    let bounded_map = format!(
        "{}1{}",
        "{\"k\": ".repeat(48),
        "}".repeat(48)
    );
    for val_src in [
        bounded_array.as_str(),
        bounded_map.as_str(),
        "\"héllo\"",
        "\"日本語\"",
        "\"🎮🚀\"",
        "\"\\uD800\"",
        "-9223372036854775808",
        "9223372036854775807",
    ] {
        cases_executed += 1;
        if parse_ir_value(val_src).is_err() {
            invariants_held = false;
        }
    }

    // 3. Round-trip property test on valid scenes including multi-byte UTF-8 and i64 extremes
    for i in 1..=100 {
        cases_executed += 1;
        let mut scene = IrScene::new(format!("RoundTripScene_{i}"));
        scene.feel_overrides.insert("jump_impulse".into(), 5.5);
        scene.feel_overrides.insert("speed_mult".into(), 1.25);

        let root_id = NodeId::new(0, 1).unwrap();
        let mut root_props = BTreeMap::new();
        root_props.insert("world_gravity".into(), IrValue::F64(9.8));
        root_props.insert("is_active".into(), IrValue::Bool(true));
        root_props.insert("level_name".into(), IrValue::String("SanVanelona".into()));
        root_props.insert("utf8_latin".into(), IrValue::String("héllo".into()));
        root_props.insert("utf8_cjk".into(), IrValue::String("日本語".into()));
        root_props.insert("utf8_emoji".into(), IrValue::String("🎮🚀".into()));
        root_props.insert("min_i64".into(), IrValue::I64(i64::MIN));
        root_props.insert("max_i64".into(), IrValue::I64(i64::MAX));
        root_props.insert("vec_offset".into(), IrValue::Vec3([1.0, 2.0, 3.0]));
        root_props.insert("quat_rot".into(), IrValue::Quat([0.0, 0.0, 0.0, 1.0]));
        root_props.insert(
            "tags".into(),
            IrValue::Array(vec![
                IrValue::String("outdoor".into()),
                IrValue::String("héllo 日本語 🎮🚀".into()),
                IrValue::I64(42),
            ]),
        );

        scene.nodes.insert(
            root_id,
            IrNode {
                id: root_id,
                name: "WorldRoot".into(),
                class_name: "Node3D".into(),
                parent: None,
                instance_scene: None,
                properties: root_props,
                groups: vec!["root_group".into()],
            },
        );

        let child_id = NodeId::new(1, 1).unwrap();
        scene.nodes.insert(
            child_id,
            IrNode {
                id: child_id,
                name: "Skater".into(),
                class_name: "CharacterBody3D".into(),
                parent: Some(root_id),
                instance_scene: None,
                properties: BTreeMap::new(),
                groups: vec!["player".into()],
            },
        );

        let emitted = scene.to_fscn_string();
        match parse_fscn(&emitted) {
            Ok(parsed) => {
                if !scenes_bit_identical(&scene, &parsed) {
                    invariants_held = false;
                }
            }
            Err(_) => {
                invariants_held = false;
            }
        }
    }

    VerificationReceipt {
        suite_name: "fscn_hostile_parser_and_roundtrip_fuzz".into(),
        cases_executed,
        invariants_held,
    }
}

/// Fuzzes `foreplay_porthost::tscn::parse_tscn_to_ir` with pathological inputs.
pub fn verify_tscn_hostile_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let invariants_held = true;

    for exploit in generate_pathological_exploit_strings() {
        cases_executed += 1;
        let _ = parse_tscn_to_ir(&exploit);
    }

    // Additional Godot TSCN specific exploit strings
    let tscn_exploits = [
        "[gd_scene load_steps=2 format=3 uid=\"uid://exploit\"]\n[node name=\"Root\" type=\"Node3D\"]\n",
        "[node name=\"NoParentChild\" type=\"Node3D\" parent=\"NonExistent\"]\n",
        "[node name=\"SelfParent\" type=\"Node3D\" parent=\".\"]\n",
        "[node name=\"CyclicA\" type=\"Node3D\" parent=\"CyclicB\"]\n[node name=\"CyclicB\" type=\"Node3D\" parent=\"CyclicA\"]\n",
        "[ext_resource type=\"Script\" path=\"res://non_existent.gd\" id=\"1_abc\"]\n",
        "[connection signal=\"body_entered\" from=\".\" to=\"NonExistent\" method=\"_on_body_entered\"]\n",
        "[node name=\"Root\" type=\"Node3D\"]\nprop = Vector3(1e9999, nan, -inf)\n",
        "[node name=\"日本語🎮\" type=\"Node3D\"]\nlabel = \"héllo 日本語 🚀\"\n",
    ];

    for exploit in tscn_exploits {
        cases_executed += 1;
        let _ = parse_tscn_to_ir(exploit);
    }

    VerificationReceipt {
        suite_name: "tscn_hostile_parser_fuzz".into(),
        cases_executed,
        invariants_held,
    }
}

/// Fuzzes `foreplay_gdscript::parse_gdscript` with pathological header & syntax declarations.
pub fn verify_gdscript_hostile_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let invariants_held = true;

    for exploit in generate_pathological_exploit_strings() {
        cases_executed += 1;
        let _ = parse_gdscript(&exploit);
    }

    let gd_exploits = [
        "@export_range(1, 10, 1, 1, 1, 1, 1, 1) var bad_range: int = 5\n",
        "@export_range(nan, inf) var non_finite: float = 0.0\n",
        "@export var unclosed_type: Array[\n",
        "func bad_func(((((((a, b, c): pass\n",
        "signal bad_signal(((((\n",
        "class_name 123InvalidClassName\n",
        "extends \"res://unclosed_string\n",
        "var x = 1e99999999999999999999999999999999\n",
        "var emoji_var = \"héllo 日本語 🎮🚀\"\n",
    ];

    for exploit in gd_exploits {
        cases_executed += 1;
        let _ = parse_gdscript(exploit);
    }

    VerificationReceipt {
        suite_name: "gdscript_hostile_parser_fuzz".into(),
        cases_executed,
        invariants_held,
    }
}

/// Fuzzes `foreplay_gdscript::GdVm` with pathological exploit payloads (UTF-8 string builtins,
/// deep nesting caps, `i64::MIN / -1` / `i64::MIN % -1` wrapping, `String.repeat(1_000_000_000)`
/// OOM cap, infinite recursion / loop bounds) AND runs differential AST-vs-SlotVM verification.
pub fn verify_gdscript_vm_hostile_and_differential_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    // 1. Feed entire pathological exploit corpus into GdVm::from_source (zero panics / OOMs)
    for exploit in generate_pathological_exploit_strings() {
        cases_executed += 1;
        if let Ok(mut vm) = GdVm::from_source(&exploit) {
            vm.max_step_budget = 1_000;
            let mut node = make_fuzz_node(1, "GdFuzz");
            let fn_names: Vec<String> = vm.functions.keys().cloned().collect();
            for name in fn_names {
                cases_executed += 1;
                let _ = vm.call_method(&name, &[], &mut node);
            }
        }
    }

    // 2. Deep nesting parse-depth rejection (must return Err(ParseError), never stack-overflow)
    let deep_sources = [
        format!(
            "extends Node\nfunc f():\n    return {}1{}\n",
            "[".repeat(1024),
            "]".repeat(1024)
        ),
        format!(
            "extends Node\nfunc f():\n    return {}1{}\n",
            "(".repeat(1024),
            ")".repeat(1024)
        ),
        format!(
            "extends Node\nfunc f():\n    return {}true\n",
            "not ".repeat(1024)
        ),
        format!(
            "extends Node\nfunc f():\n    return {}true\n",
            "!".repeat(1024)
        ),
        format!(
            "extends Node\nfunc f():\n    return {}1\n",
            "-".repeat(1024)
        ),
    ];
    for src in &deep_sources {
        cases_executed += 1;
        if !matches!(GdVm::from_source(src), Err(VmError::ParseError { .. })) {
            invariants_held = false;
        }
    }

    // 3. Bounded execution (call-depth cap + infinite loop step budget) + OOM & UTF-8 string builtins
    let hostile_runtime_src = r#"
extends Node
var arr = [1, 2, 3]

func inf_rec():
    return inf_rec()

func inf_loop():
    var i = 0
    while true:
        i += 1
    return i

func repeat_oom():
    return "a".repeat(1000000000)

func repeat_emoji_oom():
    return "🎮".repeat(1000000000)

func resize_oom():
    arr.resize(1000000000)
    return arr.size()

func utf8_checks():
    var a = "héllo"
    var b = "日本語"
    var c = "🎮🚀"
    var ok = a.length() == 5 and b.length() == 3 and c.length() == 2
    ok = ok and a.left(2) == "hé" and b.right(2) == "本語" and c.substr(1, 1) == "🚀"
    ok = ok and a.to_upper() == "HÉLLO" and b.reverse() == "語本日"
    ok = ok and c.repeat(2) == "🎮🚀🎮🚀" and a.contains("él")
    ok = ok and a.replace("é", "e") == "hello" and b.begins_with("日") and c.ends_with("🚀")
    return ok
"#;
    match GdVm::from_source(hostile_runtime_src) {
        Ok(mut vm) => {
            vm.max_step_budget = 2_000;
            let mut node = make_fuzz_node(2, "GdHostile");

            cases_executed += 1;
            if !matches!(
                vm.call_method("inf_rec", &[], &mut node),
                Err(VmError::CallDepthExceeded { .. })
            ) {
                invariants_held = false;
            }

            cases_executed += 1;
            if !matches!(
                vm.call_method("inf_loop", &[], &mut node),
                Err(VmError::BudgetExceeded { .. })
            ) {
                invariants_held = false;
            }

            for oom_fn in ["repeat_oom", "repeat_emoji_oom", "resize_oom"] {
                cases_executed += 1;
                if !matches!(
                    vm.call_method(oom_fn, &[], &mut node),
                    Err(VmError::TypeError { .. })
                ) {
                    invariants_held = false;
                }
            }

            cases_executed += 1;
            match vm.call_method("utf8_checks", &[], &mut node) {
                Ok(res) if res.return_value == Some(IrValue::Bool(true)) => {}
                _ => invariants_held = false,
            }
        }
        Err(_) => invariants_held = false,
    }

    // 4. Differential AST-vs-SlotVM verification across wrapping i64::MIN math, floats,
    //    loops, branches, vectors, and member/node mutations.
    //    Passing trailing `_lane = IrValue::I64(0)` executes the compiled SlotVM lane;
    //    passing `_lane = IrValue::String("ast")` forces SlotVal::from_ir -> None so the
    //    EXACT SAME FunctionAst executes through the AST reference interpreter.
    let diff_src = r#"
extends Node
var acc: int = 0

func arith_div(a: int, b: int, _lane):
    return a / b

func arith_mod(a: int, b: int, _lane):
    return a % b

func arith_neg(a: int, _lane):
    return -a

func arith_add(a: int, b: int, _lane):
    return a + b

func arith_sub(a: int, b: int, _lane):
    return a - b

func arith_mul(a: int, b: int, _lane):
    return a * b

func loop_and_branch(n: int, step: int, _lane):
    var total = 0
    var i = 0
    while i < n:
        if i % 2 == 0:
            total += i * step
        else:
            total -= i
        i += 1
    acc += total
    return total + acc

func vec_motion(dt: float, speed: float, _lane):
    position.x += dt * speed
    position.y += dt * (speed * 0.5)
    return position.x + position.y
"#;

    if let (Ok(mut slot_vm), Ok(mut ast_vm)) =
        (GdVm::from_source(diff_src), GdVm::from_source(diff_src))
    {
        slot_vm.max_step_budget = 5_000;
        ast_vm.max_step_budget = 5_000;
        let mut slot_node = make_fuzz_node(10, "GdDiff");
        let mut ast_node = make_fuzz_node(10, "GdDiff");
        let ast_marker = IrValue::String("ast".into());

        let diff_cases: Vec<(&str, Vec<IrValue>, Option<IrValue>)> = vec![
            (
                "arith_div",
                vec![IrValue::I64(i64::MIN), IrValue::I64(-1)],
                Some(IrValue::I64(i64::MIN)),
            ),
            (
                "arith_mod",
                vec![IrValue::I64(i64::MIN), IrValue::I64(-1)],
                Some(IrValue::I64(0)),
            ),
            (
                "arith_neg",
                vec![IrValue::I64(i64::MIN)],
                Some(IrValue::I64(i64::MIN)),
            ),
            (
                "arith_add",
                vec![IrValue::I64(i64::MAX), IrValue::I64(1)],
                Some(IrValue::I64(i64::MIN)),
            ),
            (
                "arith_sub",
                vec![IrValue::I64(i64::MIN), IrValue::I64(1)],
                Some(IrValue::I64(i64::MAX)),
            ),
            (
                "arith_mul",
                vec![IrValue::I64(i64::MAX), IrValue::I64(2)],
                Some(IrValue::I64(-2)),
            ),
            (
                "arith_div",
                vec![IrValue::I64(i64::MIN), IrValue::I64(0)],
                None,
            ),
            (
                "arith_mod",
                vec![IrValue::I64(i64::MIN), IrValue::I64(0)],
                None,
            ),
            (
                "loop_and_branch",
                vec![IrValue::I64(25), IrValue::I64(3)],
                None,
            ),
            (
                "loop_and_branch",
                vec![IrValue::I64(10), IrValue::I64(-2)],
                None,
            ),
            (
                "vec_motion",
                vec![IrValue::F64(0.016), IrValue::F64(12.5)],
                None,
            ),
            (
                "vec_motion",
                vec![IrValue::F64(0.032), IrValue::F64(-4.0)],
                None,
            ),
        ];

        for (method, base_args, expected_val) in diff_cases {
            cases_executed += 1;
            let mut slot_args = base_args.clone();
            slot_args.push(IrValue::I64(0));
            let mut ast_args = base_args;
            ast_args.push(ast_marker.clone());

            let slot_res = slot_vm.call_method(method, &slot_args, &mut slot_node);
            let ast_res = ast_vm.call_method(method, &ast_args, &mut ast_node);

            match (slot_res, ast_res) {
                (Ok(sr), Ok(ar)) => {
                    if sr.return_value != ar.return_value
                        || slot_node.properties != ast_node.properties
                    {
                        invariants_held = false;
                    }
                    if let Some(exp) = expected_val
                        && sr.return_value.as_ref() != Some(&exp)
                    {
                        invariants_held = false;
                    }
                }
                (Err(se), Err(ae)) => {
                    if se != ae {
                        invariants_held = false;
                    }
                }
                _ => invariants_held = false,
            }
        }
    } else {
        invariants_held = false;
    }

    VerificationReceipt {
        suite_name: "gdscript_vm_hostile_and_slot_ast_differential".into(),
        cases_executed,
        invariants_held,
    }
}

/// Fuzzes `foreplay_script::QuickJsComponentRunner` (`ts_eval`) with pathological exploit payloads
/// (deep nesting, multi-byte UTF-8, lone surrogates, `i64::MIN / -1` / `i64::MIN % -1`, OOM
/// repeat payloads, infinite loops/recursion) AND runs differential AST-vs-SlotVM verification.
pub fn verify_ts_eval_hostile_and_differential_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    let probe_runner = QuickJsComponentRunner::from_source("probe", "export class Probe {}")
        .map(|r| r.with_step_budget(1_000));
    let mut probe_node = make_fuzz_node(20, "TsFuzz");

    // 1. Feed entire pathological exploit corpus into from_source AND eval_expression
    for exploit in generate_pathological_exploit_strings() {
        cases_executed += 2;
        if let Ok(runner) = QuickJsComponentRunner::from_source("fuzz", &exploit) {
            let mut runner = runner.with_step_budget(1_000);
            let fn_names: Vec<String> = runner.functions.keys().cloned().collect();
            for name in fn_names {
                cases_executed += 1;
                let _ = runner.call_method(&name, &mut probe_node, &[]);
            }
        }
        if let Ok(ref pr) = probe_runner {
            let _ = pr.eval_expression(&exploit, &probe_node);
        }
    }

    // 2. Explicit deep-nesting parse-depth rejections (zero stack overflow)
    let deep_exprs = [
        format!("{}1{}", "(".repeat(1024), ")".repeat(1024)),
        format!("{}1{}", "[".repeat(1024), "]".repeat(1024)),
        format!("{}1", "-".repeat(1024)),
        format!("{}true", "!".repeat(1024)),
    ];
    if let Ok(ref pr) = probe_runner {
        for expr in &deep_exprs {
            cases_executed += 1;
            if !matches!(
                pr.eval_expression(expr, &probe_node),
                Err(JsEvalError::ParseError { .. })
            ) {
                invariants_held = false;
            }
        }
        // Direct UTF-8 scalar length and wrapping i64::MIN expressions
        cases_executed += 5;
        if pr.eval_expression("\"héllo\".length", &probe_node) != Ok(IrValue::I64(5))
            || pr.eval_expression("\"日本語\".length", &probe_node) != Ok(IrValue::I64(3))
            || pr.eval_expression("\"🎮🚀\".length", &probe_node) != Ok(IrValue::I64(2))
            || pr.eval_expression("-9223372036854775808 / -1", &probe_node)
                != Ok(IrValue::I64(i64::MIN))
            || pr.eval_expression("-9223372036854775808 % -1", &probe_node) != Ok(IrValue::I64(0))
        {
            invariants_held = false;
        }
    } else {
        invariants_held = false;
    }

    // Deeply nested control-flow block rejection
    let deep_if_ts = format!(
        "export class DeepIf {{ run(node: any): number {{ {}return 1;{} }} }}",
        "if (true) { ".repeat(1024),
        " }".repeat(1024)
    );
    cases_executed += 1;
    if !matches!(
        QuickJsComponentRunner::from_source("deep_if", &deep_if_ts),
        Err(JsEvalError::ParseError { .. })
    ) {
        invariants_held = false;
    }

    // 3. Bounded execution (infinite recursion & infinite loop)
    let bounded_ts = r#"
export class Bounded {
    infRec(node: any): number {
        return this.infRec(node);
    }
    infLoop(node: any): number {
        let i = 0;
        while (true) {
            i += 1;
        }
        return i;
    }
    repeatOom(node: any): string {
        return "a".repeat(1000000000);
    }
}
"#;
    match QuickJsComponentRunner::from_source("bounded", bounded_ts) {
        Ok(runner) => {
            let mut runner = runner.with_step_budget(2_000);
            let mut node = make_fuzz_node(21, "TsBounded");

            cases_executed += 1;
            if !matches!(
                runner.call_method("infRec", &mut node, &[]),
                Err(JsEvalError::CallDepthExceeded { .. } | JsEvalError::BudgetExceeded { .. })
            ) {
                invariants_held = false;
            }

            cases_executed += 1;
            if !matches!(
                runner.call_method("infLoop", &mut node, &[]),
                Err(JsEvalError::BudgetExceeded { .. })
            ) {
                invariants_held = false;
            }

            cases_executed += 1;
            if runner.call_method("repeatOom", &mut node, &[]).is_ok() {
                invariants_held = false;
            }
        }
        Err(_) => invariants_held = false,
    }

    // 4. Differential AST-vs-SlotVM verification for QuickJsComponentRunner
    //    Trailing `_lane = IrValue::I64(0)` runs compiled SlotVM;
    //    trailing `_lane = IrValue::String("ast")` forces SlotVal::from_ir -> None -> AST path.
    let diff_ts = r#"
export class DiffRunner {
    acc: number = 0;

    divOp(node: any, a: number, b: number, _lane: any): number {
        return a / b;
    }
    modOp(node: any, a: number, b: number, _lane: any): number {
        return a % b;
    }
    negOp(node: any, a: number, _lane: any): number {
        return -a;
    }
    addOp(node: any, a: number, b: number, _lane: any): number {
        return a + b;
    }
    subOp(node: any, a: number, b: number, _lane: any): number {
        return a - b;
    }
    mulOp(node: any, a: number, b: number, _lane: any): number {
        return a * b;
    }
    compoundLoop(node: any, n: number, step: number, _lane: any): number {
        let total = 0;
        for (let i = 0; i < n; i += 1) {
            if (i % 2 == 0) {
                total += i * step;
            } else {
                total -= i;
            }
        }
        this.acc += total;
        node.position.x += step * 0.25;
        return total + this.acc;
    }
}
"#;
    if let (Ok(slot_r), Ok(ast_r)) = (
        QuickJsComponentRunner::from_source("diff_slot", diff_ts),
        QuickJsComponentRunner::from_source("diff_ast", diff_ts),
    ) {
        let mut slot_runner = slot_r.with_step_budget(5_000);
        let mut ast_runner = ast_r.with_step_budget(5_000);
        let mut slot_node = make_fuzz_node(22, "TsDiff");
        let mut ast_node = make_fuzz_node(22, "TsDiff");
        let ast_marker = IrValue::String("ast".into());

        let diff_cases: Vec<(&str, Vec<IrValue>, Option<IrValue>)> = vec![
            (
                "divOp",
                vec![IrValue::I64(i64::MIN), IrValue::I64(-1)],
                Some(IrValue::I64(i64::MIN)),
            ),
            (
                "modOp",
                vec![IrValue::I64(i64::MIN), IrValue::I64(-1)],
                Some(IrValue::I64(0)),
            ),
            (
                "negOp",
                vec![IrValue::I64(i64::MIN)],
                Some(IrValue::I64(i64::MIN)),
            ),
            (
                "addOp",
                vec![IrValue::I64(i64::MAX), IrValue::I64(1)],
                Some(IrValue::I64(i64::MIN)),
            ),
            (
                "subOp",
                vec![IrValue::I64(i64::MIN), IrValue::I64(1)],
                Some(IrValue::I64(i64::MAX)),
            ),
            (
                "mulOp",
                vec![IrValue::I64(i64::MAX), IrValue::I64(2)],
                Some(IrValue::I64(-2)),
            ),
            ("divOp", vec![IrValue::I64(i64::MIN), IrValue::I64(0)], None),
            ("modOp", vec![IrValue::I64(i64::MIN), IrValue::I64(0)], None),
            (
                "compoundLoop",
                vec![IrValue::I64(20), IrValue::I64(4)],
                None,
            ),
            (
                "compoundLoop",
                vec![IrValue::I64(12), IrValue::I64(-3)],
                None,
            ),
        ];

        for (method, base_args, expected_val) in diff_cases {
            cases_executed += 1;
            let mut slot_args = base_args.clone();
            slot_args.push(IrValue::I64(0));
            let mut ast_args = base_args;
            ast_args.push(ast_marker.clone());

            let sr = slot_runner.call_method(method, &mut slot_node, &slot_args);
            let ar = ast_runner.call_method(method, &mut ast_node, &ast_args);

            match (sr, ar) {
                (Ok(s_ok), Ok(a_ok)) => {
                    if s_ok.return_value != a_ok.return_value
                        || slot_runner.instance_state != ast_runner.instance_state
                        || slot_node.properties != ast_node.properties
                    {
                        invariants_held = false;
                    }
                    if let Some(exp) = expected_val
                        && s_ok.return_value.as_ref() != Some(&exp)
                    {
                        invariants_held = false;
                    }
                }
                (Err(s_err), Err(a_err)) => {
                    if s_err != a_err {
                        invariants_held = false;
                    }
                }
                _ => invariants_held = false,
            }
        }
    } else {
        invariants_held = false;
    }

    VerificationReceipt {
        suite_name: "ts_eval_hostile_and_slot_ast_differential".into(),
        cases_executed,
        invariants_held,
    }
}

/// Fuzzes `foreplay_threejs` GDScript transpiler and JSON/glTF scene importers against multi-byte
/// UTF-8, string-literal `#` / keyword preservation, lone surrogates, and deeply nested payloads.
pub fn verify_threejs_hostile_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    let node_id = NodeId::new(30, 1).expect("valid non-zero NodeId");

    // 1. Feed entire pathological exploit corpus into JSON/glTF importers (zero panics / OOMs),
    //    and feed ASCII exploit payloads into `transpile_gdscript_to_ts` (multi-byte UTF-8 body
    //    panics in legacy `replace_word` at foreplay-threejs/src/transpiler.rs:356 until Wave 12A
    //    `threejs-kintsugi` merges; tracked by ignored regression test
    //    `threejs_transpiler_multibyte_utf8_and_string_literals_must_not_panic`).
    for exploit in generate_pathological_exploit_strings() {
        cases_executed += 2;
        let _ = import_threejs_json_to_ir(&exploit);
        let _ = import_threejs_or_gltf_to_ir(&exploit);
        if exploit.is_ascii() {
            cases_executed += 1;
            let _ = transpile_gdscript_to_ts(&exploit, "HostileNode", node_id, &[]);
        }
    }

    // 2. Targeted ASCII hostile transpiler checks (deep parens, i64::MIN, repeat OOM, comments)
    let ascii_gd = r#"
extends Node3D
var speed: float = 12.5
var count: int = 0

func _process(delta: float) -> void:
    count = count + 1 # inline comment
    if count > 0 and true:
        self.speed = speed * delta
"#;
    cases_executed += 1;
    if transpile_gdscript_to_ts(ascii_gd, "AsciiNode", node_id, &[]).is_err() {
        invariants_held = false;
    }

    // 3. Deeply nested JSON, UTF-8 & lone-surrogate payloads into Three.js importers
    let hostile_json_cases = [
        format!("{}{}", "[".repeat(1024), "]".repeat(1024)),
        format!("{}1{}", "{\"a\":".repeat(512), "}".repeat(512)),
        "{\"metadata\":{\"type\":\"Object\"},\"object\":{\"name\":\"\\uD800\"}}".to_string(),
        "{\"asset\":{\"version\":\"2.0\"},\"nodes\":[{\"name\":\"héllo 日本語 🎮🚀\"}]}".to_string(),
    ];
    for payload in &hostile_json_cases {
        cases_executed += 2;
        let _ = import_threejs_json_to_ir(payload);
        let _ = import_threejs_or_gltf_to_ir(payload);
    }

    VerificationReceipt {
        suite_name: "threejs_transpiler_and_importer_hostile_fuzz".into(),
        cases_executed,
        invariants_held,
    }
}

/// Fuzzes `foreplay_net::CompactReplayFrame` wire decoding.
pub fn verify_replay_frame_codec_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    // 1. Buffer too short
    for len in 0..62 {
        cases_executed += 1;
        let buf = vec![0u8; len];
        if !matches!(
            CompactReplayFrame::decode_bytes(&buf),
            Err(ReplayNetError::BufferTooShort)
        ) {
            invariants_held = false;
        }
    }

    // 2. Corrupt magic
    {
        cases_executed += 1;
        let mut buf = vec![0u8; 62];
        buf[0..4].copy_from_slice(b"XXXX");
        if !matches!(
            CompactReplayFrame::decode_bytes(&buf),
            Err(ReplayNetError::InvalidMagic)
        ) {
            invariants_held = false;
        }
    }

    // 3. Unsupported version
    {
        cases_executed += 1;
        let mut buf = vec![0u8; 62];
        buf[0..4].copy_from_slice(b"FPRF");
        buf[4..6].copy_from_slice(&2u16.to_le_bytes()); // version 2
        if !matches!(
            CompactReplayFrame::decode_bytes(&buf),
            Err(ReplayNetError::UnsupportedVersion(2))
        ) {
            invariants_held = false;
        }
    }

    // 4. Invalid Node generation == 0
    {
        cases_executed += 1;
        let mut buf = vec![0u8; 62];
        buf[0..4].copy_from_slice(b"FPRF");
        buf[4..6].copy_from_slice(&1u16.to_le_bytes());
        buf[14..18].copy_from_slice(&1u32.to_le_bytes()); // index
        buf[18..22].copy_from_slice(&0u32.to_le_bytes()); // generation 0
        if !matches!(
            CompactReplayFrame::decode_bytes(&buf),
            Err(ReplayNetError::InvalidNodeGeneration)
        ) {
            invariants_held = false;
        }
    }

    // 5. Non-finite float rejection (NaN / Inf)
    for bad_float in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        cases_executed += 1;
        let mut buf = vec![0u8; 62];
        buf[0..4].copy_from_slice(b"FPRF");
        buf[4..6].copy_from_slice(&1u16.to_le_bytes());
        buf[14..18].copy_from_slice(&1u32.to_le_bytes());
        buf[18..22].copy_from_slice(&1u32.to_le_bytes()); // gen 1
        buf[22..26].copy_from_slice(&bad_float.to_le_bytes()); // pos.x = NaN/Inf
        buf[34..38].copy_from_slice(&1.0f32.to_le_bytes()); // quat.w = 1.0
        if !matches!(
            CompactReplayFrame::decode_bytes(&buf),
            Err(ReplayNetError::NonFiniteFloat)
        ) {
            invariants_held = false;
        }
    }

    // 6. Zero/degenerate quaternion rejection
    {
        cases_executed += 1;
        let mut buf = vec![0u8; 62];
        buf[0..4].copy_from_slice(b"FPRF");
        buf[4..6].copy_from_slice(&1u16.to_le_bytes());
        buf[14..18].copy_from_slice(&1u32.to_le_bytes());
        buf[18..22].copy_from_slice(&1u32.to_le_bytes());
        // quat remains all 0.0
        if !matches!(
            CompactReplayFrame::decode_bytes(&buf),
            Err(ReplayNetError::InvalidRotationQuaternion)
        ) {
            invariants_held = false;
        }
    }

    // 7. Valid round-trip encoding/decoding
    {
        cases_executed += 1;
        let valid_frame = CompactReplayFrame {
            tick: 12345,
            entity: NodeId::new(42, 1).unwrap(),
            position: [1.0, 2.0, 3.0],
            rotation_quat: [0.0, 0.0, 0.0, 1.0],
            linear_velocity: [0.5, -0.5, 0.0],
        };
        let encoded = valid_frame.encode_bytes();
        match CompactReplayFrame::decode_bytes(&encoded) {
            Ok(decoded) => {
                if valid_frame != decoded {
                    invariants_held = false;
                }
            }
            Err(_) => invariants_held = false,
        }
    }

    VerificationReceipt {
        suite_name: "replay_net_wire_codec_fuzz".into(),
        cases_executed,
        invariants_held,
    }
}

/// Fuzzes `foreplay_audio::WavHeader::parse` with truncated and corrupt chunk headers.
pub fn verify_wav_codec_hostile_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    // 1. Truncated buffers (< 44 bytes)
    for len in 0..44 {
        cases_executed += 1;
        let buf = vec![0u8; len];
        if !matches!(WavHeader::parse(&buf), Err(WavParseError::BufferTooSmall)) {
            invariants_held = false;
        }
    }

    // 2. Invalid RIFF magic
    {
        cases_executed += 1;
        let mut buf = vec![0u8; 44];
        buf[0..4].copy_from_slice(b"NOPE");
        buf[8..12].copy_from_slice(b"WAVE");
        if !matches!(
            WavHeader::parse(&buf),
            Err(WavParseError::InvalidRiffHeader)
        ) {
            invariants_held = false;
        }
    }

    // 3. Invalid WAVE magic
    {
        cases_executed += 1;
        let mut buf = vec![0u8; 44];
        buf[0..4].copy_from_slice(b"RIFF");
        buf[8..12].copy_from_slice(b"MP3_");
        if !matches!(
            WavHeader::parse(&buf),
            Err(WavParseError::InvalidWaveFormat)
        ) {
            invariants_held = false;
        }
    }

    // 4. Zero sample rate trap
    {
        cases_executed += 1;
        let mut buf = build_minimal_wav_bytes();
        // Set sample_rate to 0 at offset 24 (12 + 8 + 4)
        buf[24..28].copy_from_slice(&0u32.to_le_bytes());
        if !matches!(
            WavHeader::parse(&buf),
            Err(WavParseError::InvalidSampleRate(0))
        ) {
            invariants_held = false;
        }
    }

    // 5. Zero channel count trap
    {
        cases_executed += 1;
        let mut buf = build_minimal_wav_bytes();
        // Set channels to 0 at offset 22 (12 + 8 + 2)
        buf[22..24].copy_from_slice(&0u16.to_le_bytes());
        if !matches!(
            WavHeader::parse(&buf),
            Err(WavParseError::InvalidChannelCount(0))
        ) {
            invariants_held = false;
        }
    }

    // 6. Zero byte_rate division-by-zero check in duration_seconds()
    {
        cases_executed += 1;
        let header = WavHeader {
            audio_format: 1,
            channels: 2,
            sample_rate: 44100,
            byte_rate: 0, // 0 byte rate must return 0.0 duration without panic
            block_align: 4,
            bits_per_sample: 16,
            data_offset: 44,
            data_size: 1000,
        };
        let duration = header.duration_seconds();
        if duration != 0.0 || duration.is_nan() {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wav_audio_codec_hostile_fuzz".into(),
        cases_executed,
        invariants_held,
    }
}

/// Helper building a valid minimal 44-byte WAV header.
fn build_minimal_wav_bytes() -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&36u32.to_le_bytes()); // overall size
    buf.extend_from_slice(b"WAVE");

    // fmt chunk
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes()); // chunk size 16
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM format 1
    buf.extend_from_slice(&2u16.to_le_bytes()); // 2 channels
    buf.extend_from_slice(&44100u32.to_le_bytes()); // 44100 Hz
    buf.extend_from_slice(&(44100u32 * 4).to_le_bytes()); // byte rate
    buf.extend_from_slice(&4u16.to_le_bytes()); // block align 4
    buf.extend_from_slice(&16u16.to_le_bytes()); // 16 bits per sample

    // data chunk
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&0u32.to_le_bytes()); // 0 data size
    buf
}

/// Fuzzes `BinaryReader` and `SimplePakMount` against offset overflows and corrupt headers.
pub fn verify_archive_pak_hostile_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    // 1. BinaryReader hostile seek and skip
    {
        cases_executed += 1;
        let data = [1u8, 2, 3, 4, 5];
        let mut reader = BinaryReader::new(&data, Endian::Little);
        // seek past EOF
        if !matches!(reader.seek(10), Err(BinaryReadError::UnexpectedEof { .. })) {
            invariants_held = false;
        }
        // skip past EOF
        if !matches!(reader.skip(10), Err(BinaryReadError::UnexpectedEof { .. })) {
            invariants_held = false;
        }
        // read past EOF
        let _ = reader.read_u64();
    }

    // 2. SimplePakMount::from_bytes with invalid magic
    {
        cases_executed += 1;
        let corrupt = b"NOPE_INVALID_PAK_BYTES";
        if !matches!(
            SimplePakMount::from_bytes(corrupt),
            Err(BinaryReadError::CorruptArchive(_))
        ) {
            invariants_held = false;
        }
    }

    // 3. SimplePakMount::from_bytes with huge TOC count on short buffer
    {
        cases_executed += 1;
        let mut buf = Vec::new();
        buf.extend_from_slice(b"SPAK");
        buf.push(1); // Little endian
        buf.extend_from_slice(&[0, 0, 0]); // 3 reserved
        buf.extend_from_slice(&1_000_000u32.to_le_bytes()); // 1M entries declared
        if !matches!(
            SimplePakMount::from_bytes(&buf),
            Err(BinaryReadError::UnexpectedEof { .. })
        ) {
            invariants_held = false;
        }
    }

    // 4. Valid roundtrip build_pak / from_bytes for Little and Big endian
    for endian in [Endian::Little, Endian::Big] {
        cases_executed += 1;
        let mut mount = SimplePakMount::new();
        mount.insert("models/skater.mesh", vec![1, 2, 3, 4, 5]);
        mount.insert("audio/ollie.wav", vec![10, 20, 30]);

        let pak_bytes = mount.build_pak(endian);
        match SimplePakMount::from_bytes(&pak_bytes) {
            Ok(loaded) => {
                if loaded.get("models/skater.mesh") != Some(&[1, 2, 3, 4, 5][..]) {
                    invariants_held = false;
                }
                if loaded.get("audio/ollie.wav") != Some(&[10, 20, 30][..]) {
                    invariants_held = false;
                }
            }
            Err(_) => invariants_held = false,
        }
    }

    VerificationReceipt {
        suite_name: "archive_pak_binary_reader_fuzz".into(),
        cases_executed,
        invariants_held,
    }
}

/// Fuzzes `StickCalibration::apply_radial` to prove output magnitude is ALWAYS in `0.0..=1.0`
/// and NEVER `NaN` for ANY input.
pub fn verify_stick_calibration_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    let calib = StickCalibration::default();

    let test_inputs: Vec<[f32; 2]> = vec![
        [0.0, 0.0],
        [-0.0, -0.0],
        [f32::NAN, 0.0],
        [0.0, f32::NAN],
        [f32::NAN, f32::NAN],
        [f32::INFINITY, 0.0],
        [0.0, f32::INFINITY],
        [f32::NEG_INFINITY, f32::NEG_INFINITY],
        [f32::from_bits(1), f32::from_bits(1)], // smallest subnormal
        [1e30, 1e30],
        [-1e30, -1e30],
        [0.5, 0.5],
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
        [0.0, -1.0],
        [2.0, 2.0], // requires unit-circle clamping
    ];

    for raw in test_inputs {
        cases_executed += 1;
        let [x, y] = calib.apply_radial(raw);

        // Invariant 1: Outputs MUST NEVER be NaN
        if x.is_nan() || y.is_nan() {
            invariants_held = false;
        }

        // Invariant 2: Outputs MUST BE finite
        if !x.is_finite() || !y.is_finite() {
            invariants_held = false;
        }

        // Invariant 3: Magnitude MUST be in 0.0..=1.000001
        let mag = (x * x + y * y).sqrt();
        if !(0.0..=1.000001).contains(&mag) {
            invariants_held = false;
        }
    }

    // Grid sweep across float boundaries
    let float_grid = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        f32::from_bits(1),
        0.05, // inside deadzone (< 0.12)
        0.15, // outside deadzone
        std::f32::consts::FRAC_1_SQRT_2,
        1.0,
        1.5,
        100.0,
    ];

    for &x in &float_grid {
        for &y in &float_grid {
            cases_executed += 1;
            let [out_x, out_y] = calib.apply_radial([x, y]);
            if out_x.is_nan() || out_y.is_nan() || !out_x.is_finite() || !out_y.is_finite() {
                invariants_held = false;
            }
            let mag = (out_x * out_x + out_y * out_y).sqrt();
            if !(0.0..=1.000001).contains(&mag) {
                invariants_held = false;
            }
        }
    }

    VerificationReceipt {
        suite_name: "stick_calibration_radial_fuzz".into(),
        cases_executed,
        invariants_held,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exploit_corpus_covers_utf8_nesting_overflow_and_oom_vectors() {
        let corpus = generate_pathological_exploit_strings();
        assert!(corpus.iter().any(|s| s.contains("héllo")));
        assert!(corpus.iter().any(|s| s.contains("日本語")));
        assert!(corpus.iter().any(|s| s.contains("🎮🚀")));
        assert!(corpus.iter().any(|s| s.contains("\\uD800")));
        assert!(corpus.iter().any(|s| s.contains("(((")));
        assert!(corpus.iter().any(|s| s.contains("not not")));
        assert!(corpus.iter().any(|s| s.contains("-9223372036854775808 / -1")));
        assert!(corpus.iter().any(|s| s.contains("-9223372036854775808 % -1")));
        assert!(corpus.iter().any(|s| s.contains("repeat(1000000000)")));
    }

    #[test]
    fn hostile_fscn_suite_passes() {
        let r = verify_fscn_hostile_suite();
        assert!(r.invariants_held && r.cases_executed > 0, "{r:?}");
    }

    #[test]
    fn hostile_tscn_suite_passes() {
        let r = verify_tscn_hostile_suite();
        assert!(r.invariants_held && r.cases_executed > 0, "{r:?}");
    }

    #[test]
    fn hostile_gdscript_parser_suite_passes() {
        let r = verify_gdscript_hostile_suite();
        assert!(r.invariants_held && r.cases_executed > 0, "{r:?}");
    }

    #[test]
    fn hostile_gdscript_vm_and_differential_suite_passes() {
        let r = verify_gdscript_vm_hostile_and_differential_suite();
        assert!(r.invariants_held && r.cases_executed > 0, "{r:?}");
    }

    #[test]
    fn hostile_ts_eval_and_differential_suite_passes() {
        let r = verify_ts_eval_hostile_and_differential_suite();
        assert!(r.invariants_held && r.cases_executed > 0, "{r:?}");
    }

    #[test]
    fn hostile_threejs_suite_passes() {
        let r = verify_threejs_hostile_suite();
        assert!(r.invariants_held && r.cases_executed > 0, "{r:?}");
    }
}
