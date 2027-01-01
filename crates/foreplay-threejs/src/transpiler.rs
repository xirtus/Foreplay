use crate::error::ThreeJsError;
use foreplay_gdscript::{GdFunctionDef, parse_gdscript};
use foreplay_ir::{FeelSpecKnob, IrScene, IrValue, NodeId};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// Transpiles a GDScript source string into a clean, complete TypeScript `Behavior` class.
pub fn transpile_gdscript_to_ts(
    gd_source: &str,
    node_name: &str,
    node_id: NodeId,
    feel_knobs: &[FeelSpecKnob],
) -> Result<String, ThreeJsError> {
    let module = parse_gdscript(gd_source).map_err(|e| {
        ThreeJsError::Transpilation(format!("GDScript parsing failed for '{node_name}': {e}"))
    })?;

    let class_name = module
        .class_name
        .clone()
        .unwrap_or_else(|| format!("{}Behavior", sanitize_ident(node_name)));

    let lines: Vec<&str> = gd_source.lines().collect();

    let mut member_vars: BTreeSet<String> = BTreeSet::new();
    for exp in &module.exports {
        member_vars.insert(exp.name.clone());
    }
    // Single-pass index of top-level var declarations and function start lines
    let mut func_start_lines: HashMap<&str, usize> = HashMap::with_capacity(module.functions.len());
    for (line_idx, &line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        if !line.starts_with([' ', '\t']) {
            let code = strip_trailing_comment(trimmed).trim();
            if let Some(rest) = code.strip_prefix("var ") {
                let var_name = rest.split([':', '=', ' ']).next().unwrap_or("").trim();
                if !var_name.is_empty() {
                    member_vars.insert(var_name.to_string());
                }
            }
        }
        let func_rest = trimmed
            .strip_prefix("func ")
            .or_else(|| trimmed.strip_prefix("static func "));
        if let Some(rest) = func_rest {
            let fname = rest.split(['(', ' ', '\t', ':']).next().unwrap_or("").trim();
            if !fname.is_empty() {
                func_start_lines.entry(fname).or_insert(line_idx);
            }
        }
    }
    member_vars.insert("is_grounded".to_string());
    member_vars.insert("time_since_grounded".to_string());

    // Pre-build O(1) member lookup set once (including built-in kinematic fields)
    let mut member_lookup: HashSet<&str> = HashSet::with_capacity(member_vars.len() + 3);
    for var in &member_vars {
        if var != "this" {
            member_lookup.insert(var.as_str());
        }
    }
    member_lookup.insert("velocity");
    member_lookup.insert("position");
    member_lookup.insert("rotation");

    let mut ts = String::with_capacity(gd_source.len().saturating_mul(2) + 512);
    ts.push_str(&format!(
        "export class {class_name} implements Behavior {{\n"
    ));
    ts.push_str(&format!("    nodeId: number = {};\n", node_id.index));
    ts.push_str("    object3d: THREE.Object3D;\n");
    ts.push_str("    ctx?: BehaviorContext;\n");
    ts.push_str("    velocity: THREE.Vector3 = new THREE.Vector3();\n");
    ts.push_str("    position: THREE.Vector3;\n");
    ts.push_str("    rotation: THREE.Euler;\n");

    // Member fields from exports and vars
    for exp in &module.exports {
        let ts_type = map_gd_type_to_ts(exp.type_hint.as_deref());
        let default_expr = exp
            .default_value
            .as_ref()
            .map(format_ir_value_to_ts)
            .unwrap_or_else(|| default_for_ts_type(&ts_type));
        ts.push_str(&format!(
            "    {}: {} = {};\n",
            exp.name, ts_type, default_expr
        ));
    }

    // Additional detected non-exported vars
    for var_name in &member_vars {
        if !module.exports.iter().any(|e| &e.name == var_name) {
            ts.push_str(&format!("    {var_name}: any = 0;\n"));
        }
    }

    // Constructor
    ts.push_str("\n    constructor(nodeId: number, object3d: THREE.Object3D, feel: FeelStore) {\n");
    ts.push_str("        this.nodeId = nodeId;\n");
    ts.push_str("        this.object3d = object3d;\n");
    ts.push_str("        this.position = object3d.position;\n");
    ts.push_str("        this.rotation = object3d.rotation;\n");

    // Bind feel knobs
    for knob in feel_knobs {
        if member_vars.contains(&knob.key) {
            let key_js = crate::js_string_literal(&knob.key);
            ts.push_str(&format!(
                "        feel.subscribe({key_js}, (val) => {{ this.{} = val; }});\n",
                knob.key
            ));
        }
    }
    ts.push_str("    }\n\n");

    // Built-in kinematic helpers
    ts.push_str(
        "    isOnFloor(): boolean {\n\
        \x20       return this.position.y <= 0.05;\n\
        \x20   }\n\n\
        \x20   moveAndSlide(delta: number): void {\n\
        \x20       this.position.x += this.velocity.x * delta;\n\
        \x20       this.position.y += this.velocity.y * delta;\n\
        \x20       this.position.z += this.velocity.z * delta;\n\
        \x20   }\n\n\
        \x20   emitSignal(signalName: string, ...args: any[]): void {\n\
        \x20       if (this.ctx) {\n\
        \x20           this.ctx.signals.emit(this.nodeId, signalName, ...args);\n\
        \x20       }\n\
        \x20   }\n\n",
    );

    // Transpile functions directly into the output buffer
    let mut indent_stack: Vec<usize> = Vec::with_capacity(8);
    for func in &module.functions {
        let ts_func_name = match func.name.as_str() {
            "_ready" => "ready".to_string(),
            "_physics_process" => "physicsProcess".to_string(),
            "_process" => "process".to_string(),
            other => sanitize_method_name(other),
        };

        let params_ts = format_func_params(func);
        let ret_ts = func
            .return_type
            .as_deref()
            .map(|t| map_gd_type_to_ts(Some(t)))
            .unwrap_or_else(|| "void".into());

        ts.push_str(&format!("    {ts_func_name}({params_ts}): {ret_ts} {{\n"));

        let body_start = ts.len();
        if let Some(&start_line) = func_start_lines.get(func.name.as_str()) {
            transpile_function_body_into(
                &lines,
                start_line,
                &member_lookup,
                &mut indent_stack,
                &mut ts,
            );
        }
        if ts[body_start..].trim().is_empty() {
            ts.truncate(body_start);
            ts.push_str("        // pass\n");
        }

        ts.push_str("    }\n\n");
    }

    ts.push_str("}\n");
    Ok(ts)
}

fn push_spaces(out: &mut String, count: usize) {
    const SPACES: &str = "                                                                ";
    let mut rem = count;
    while rem > 0 {
        let n = rem.min(SPACES.len());
        out.push_str(&SPACES[..n]);
        rem -= n;
    }
}

fn transpile_function_body_into(
    lines: &[&str],
    start_line: usize,
    members: &HashSet<&str>,
    indent_stack: &mut Vec<usize>,
    out: &mut String,
) {
    let base_indent = count_indent(lines[start_line]);
    indent_stack.clear();

    for &line in &lines[start_line + 1..] {
        let trimmed = line.trim();

        // Inside function: check if we reached next top-level declaration
        let current_indent = count_indent(line);
        if !trimmed.is_empty() && current_indent <= base_indent {
            break;
        }

        if trimmed.is_empty() {
            out.push('\n');
            continue;
        }

        // Relative indentation within function
        let rel_indent = current_indent.saturating_sub(base_indent + 4);

        // Pop closing braces if current indent is less than top of stack
        while let Some(&top) = indent_stack.last() {
            if rel_indent < top {
                indent_stack.pop();
                push_spaces(out, 8 + indent_stack.len() * 4);
                out.push_str("}\n");
            } else {
                break;
            }
        }

        let pad_len = 8 + indent_stack.len() * 4;
        push_spaces(out, pad_len);

        // Full-line comment
        if let Some(comment) = trimmed.strip_prefix('#') {
            out.push_str("// ");
            out.push_str(comment.trim());
            out.push('\n');
            continue;
        }

        // Strip trailing comment outside string literals to detect block headers accurately
        let code = strip_trailing_comment(trimmed).trim_end();
        if let Some(header) = code.strip_suffix(':') {
            let is_block = translate_block_header_into(header, members, out);
            out.push_str(" {\n");
            if is_block {
                indent_stack.push(rel_indent + 4);
            }
            continue;
        }

        // Regular statement
        translate_statement_into(code, members, out);
        out.push('\n');
    }

    // Close any remaining open blocks
    while indent_stack.pop().is_some() {
        push_spaces(out, 8 + indent_stack.len() * 4);
        out.push_str("}\n");
    }
}

fn translate_block_header_into(
    header: &str,
    members: &HashSet<&str>,
    out: &mut String,
) -> bool {
    let trimmed = header.trim();

    if let Some(rest) = trimmed.strip_prefix("if ") {
        out.push_str("if (");
        translate_expr_into(rest.trim(), members, out);
        out.push(')');
        true
    } else if let Some(rest) = trimmed.strip_prefix("elif ") {
        out.push_str("} else if (");
        translate_expr_into(rest.trim(), members, out);
        out.push(')');
        true
    } else if trimmed == "else" {
        out.push_str("} else");
        true
    } else if let Some(rest) = trimmed.strip_prefix("while ") {
        out.push_str("while (");
        translate_expr_into(rest.trim(), members, out);
        out.push(')');
        true
    } else if let Some(rest) = trimmed.strip_prefix("for ") {
        if let Some((var, iter)) = rest.split_once(" in ") {
            out.push_str("for (const ");
            out.push_str(var.trim());
            out.push_str(" of ");
            translate_expr_into(iter.trim(), members, out);
            out.push(')');
            true
        } else {
            out.push_str("// for ");
            out.push_str(rest);
            false
        }
    } else {
        out.push_str("// ");
        out.push_str(header);
        false
    }
}

fn translate_statement_into(stmt: &str, members: &HashSet<&str>, out: &mut String) {
    let trimmed = stmt.trim();

    if trimmed == "pass" {
        out.push_str("// pass");
        return;
    }

    if let Some(comment) = trimmed.strip_prefix('#') {
        out.push_str("// ");
        out.push_str(comment.trim());
        return;
    }

    if let Some(rest) = trimmed.strip_prefix("return ") {
        out.push_str("return ");
        translate_expr_into(rest.trim(), members, out);
        out.push(';');
        return;
    }

    if trimmed == "return" {
        out.push_str("return;");
        return;
    }

    // print(...) -> console.log(...)
    if let Some(inner) = unwrap_outer_call(trimmed, "print(") {
        out.push_str("console.log(");
        translate_expr_into(inner, members, out);
        out.push_str(");");
        return;
    }

    // var x = ... -> let x = ...
    if let Some(rest) = trimmed.strip_prefix("var ") {
        if let Some((name_part, val_part)) = rest.split_once('=') {
            let name = match name_part.split_once(':') {
                Some((n, _)) => n.trim(),
                None => name_part.trim(),
            };
            out.push_str("let ");
            out.push_str(name);
            out.push_str(" = ");
            translate_expr_into(val_part.trim(), members, out);
            out.push(';');
            return;
        } else {
            let name = rest.trim().split(':').next().unwrap_or(rest.trim()).trim();
            out.push_str("let ");
            out.push_str(name);
            out.push_str(" = null;");
            return;
        }
    }

    // emit_signal("foo", args...) -> this.emitSignal("foo", args...)
    if let Some(inner) = unwrap_outer_call(trimmed, "emit_signal(") {
        out.push_str("this.emitSignal(");
        translate_expr_into(inner, members, out);
        out.push_str(");");
        return;
    }

    // move_and_slide() -> this.moveAndSlide(delta);
    if trimmed.starts_with("move_and_slide(") {
        out.push_str("this.moveAndSlide(delta);");
        return;
    }

    // Assignment or expression statement
    let expr_start = out.len();
    translate_expr_into(trimmed, members, out);
    if !out[expr_start..].ends_with(';') {
        out.push(';');
    }
}

/// Strips a trailing `# ...` GDScript comment while preserving `#` inside string literals.
///
/// UTF-8 safe: only splits at ASCII `#` (`0x23`), which can never occur inside a multi-byte
/// UTF-8 codepoint.
fn strip_trailing_comment(s: &str) -> &str {
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    while i < len {
        let b = bytes[i];
        if b == b'"' || b == b'\'' {
            let quote = b;
            let is_triple = i + 2 < len && bytes[i + 1] == quote && bytes[i + 2] == quote;
            i += if is_triple { 3 } else { 1 };
            while i < len {
                let cur = bytes[i];
                if cur == b'\\' {
                    i += 1;
                    if i < len {
                        if bytes[i] < 0x80 {
                            i += 1;
                        } else {
                            i += 1;
                            while i < len && (bytes[i] & 0xC0) == 0x80 {
                                i += 1;
                            }
                        }
                    }
                } else if cur == quote {
                    if is_triple {
                        if i + 2 < len && bytes[i + 1] == quote && bytes[i + 2] == quote {
                            i += 3;
                            break;
                        }
                        i += 1;
                    } else {
                        i += 1;
                        break;
                    }
                } else if cur >= 0x80 {
                    i += 1;
                    while i < len && bytes[i] >= 0x80 {
                        i += 1;
                    }
                } else {
                    i += 1;
                }
            }
        } else if b == b'#' {
            return &s[..i];
        } else if b >= 0x80 {
            i += 1;
            while i < len && bytes[i] >= 0x80 {
                i += 1;
            }
        } else {
            i += 1;
        }
    }

    s
}

/// If `stmt` is a single call `<prefix><inner>)` whose opening `(` in `prefix` matches the
/// final `)` at the end of `stmt` (respecting string literals), returns `Some(inner.trim())`.
fn unwrap_outer_call<'a>(stmt: &'a str, prefix: &str) -> Option<&'a str> {
    let rest = stmt.strip_prefix(prefix)?;
    let bytes = rest.as_bytes();
    let len = bytes.len();
    if len == 0 || bytes[len - 1] != b')' {
        return None;
    }

    let mut depth: usize = 1;
    let mut i = 0;
    while i < len {
        let b = bytes[i];
        if b == b'"' || b == b'\'' {
            let quote = b;
            let is_triple = i + 2 < len && bytes[i + 1] == quote && bytes[i + 2] == quote;
            i += if is_triple { 3 } else { 1 };
            while i < len {
                let cur = bytes[i];
                if cur == b'\\' {
                    i += 1;
                    if i < len {
                        if bytes[i] < 0x80 {
                            i += 1;
                        } else {
                            i += 1;
                            while i < len && (bytes[i] & 0xC0) == 0x80 {
                                i += 1;
                            }
                        }
                    }
                } else if cur == quote {
                    if is_triple {
                        if i + 2 < len && bytes[i + 1] == quote && bytes[i + 2] == quote {
                            i += 3;
                            break;
                        }
                        i += 1;
                    } else {
                        i += 1;
                        break;
                    }
                } else if cur >= 0x80 {
                    i += 1;
                    while i < len && bytes[i] >= 0x80 {
                        i += 1;
                    }
                } else {
                    i += 1;
                }
            }
            continue;
        }
        if b == b'(' {
            depth += 1;
        } else if b == b')' {
            depth -= 1;
            if depth == 0 {
                return if i == len - 1 {
                    Some(rest[..len - 1].trim())
                } else {
                    None
                };
            }
        }
        i += 1;
    }

    None
}

/// Single-pass UTF-8-safe, string- & comment-aware GDScript expression rewriter.
///
/// Preserves string literals verbatim (including `#ff00ff`, escaped quotes `\"`, and multi-byte
/// UTF-8 `"héllo 日本語 🚀"`), strips only real `#` comments outside strings, and rewrites
/// GDScript operators/constructors/member identifiers in one linear pass with zero intermediate
/// string allocations.
fn translate_expr_into(expr: &str, members: &HashSet<&str>, out: &mut String) {
    let bytes = expr.as_bytes();
    let len = bytes.len();
    let start_out_len = out.len();
    let mut i = 0;
    let mut prev_was_dot = false;
    let mut prev_was_self = false;
    let mut prev_was_self_dot = false;
    let mut prev_was_new = false;

    while i < len {
        let b = bytes[i];

        // 1. String literals ("...", '...', """...""", '''...''') — preserve verbatim!
        if b == b'"' || b == b'\'' {
            let str_start = i;
            let quote = b;
            let is_triple = i + 2 < len && bytes[i + 1] == quote && bytes[i + 2] == quote;
            i += if is_triple { 3 } else { 1 };

            while i < len {
                let cur = bytes[i];
                if cur == b'\\' {
                    i += 1;
                    if i < len {
                        if bytes[i] < 0x80 {
                            i += 1;
                        } else {
                            i += 1;
                            while i < len && (bytes[i] & 0xC0) == 0x80 {
                                i += 1;
                            }
                        }
                    }
                } else if cur == quote {
                    if is_triple {
                        if i + 2 < len && bytes[i + 1] == quote && bytes[i + 2] == quote {
                            i += 3;
                            break;
                        }
                        i += 1;
                    } else {
                        i += 1;
                        break;
                    }
                } else if cur >= 0x80 {
                    i += 1;
                    while i < len && bytes[i] >= 0x80 {
                        i += 1;
                    }
                } else {
                    i += 1;
                }
            }
            out.push_str(&expr[str_start..i]);
            prev_was_dot = false;
            prev_was_self = false;
            prev_was_self_dot = false;
            prev_was_new = false;
            continue;
        }

        // 2. Real comment outside strings -> stop scanning
        if b == b'#' {
            break;
        }

        // 3. Identifier / keyword token (ASCII fast path + UTF-8 safe continuation)
        if b.is_ascii_alphabetic() || b == b'_' {
            let id_start = i;
            i += 1;
            while i < len {
                let cb = bytes[i];
                if cb.is_ascii_alphanumeric() || cb == b'_' {
                    i += 1;
                } else if cb >= 0x80 {
                    if let Some(ch) = expr[i..].chars().next()
                        && ch.is_alphanumeric()
                    {
                        i += ch.len_utf8();
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            let ident = &expr[id_start..i];
            let next_is_lparen = i < len && bytes[i] == b'(';

            if prev_was_dot {
                if prev_was_self_dot
                    && ident == "is_on_floor"
                    && i + 1 < len
                    && bytes[i] == b'('
                    && bytes[i + 1] == b')'
                {
                    out.push_str("isOnFloor()");
                    i += 2;
                } else {
                    out.push_str(ident);
                }
                prev_was_dot = false;
                prev_was_self = false;
                prev_was_self_dot = false;
                prev_was_new = false;
            } else {
                prev_was_self = false;
                match ident {
                    "and" => {
                        out.push_str("&&");
                        prev_was_new = false;
                    }
                    "or" => {
                        out.push_str("||");
                        prev_was_new = false;
                    }
                    "not" => {
                        out.push('!');
                        while i < len && bytes[i] == b' ' {
                            i += 1;
                        }
                        prev_was_new = false;
                    }
                    "self" => {
                        out.push_str("this");
                        prev_was_self = true;
                        prev_was_new = false;
                    }
                    "is_on_floor"
                        if i + 1 < len && bytes[i] == b'(' && bytes[i + 1] == b')' =>
                    {
                        out.push_str("this.isOnFloor()");
                        i += 2;
                        prev_was_new = false;
                    }
                    "Vector3" if next_is_lparen && !prev_was_new => {
                        out.push_str("new THREE.Vector3");
                        prev_was_new = false;
                    }
                    "Vector2" if next_is_lparen && !prev_was_new => {
                        out.push_str("new THREE.Vector2");
                        prev_was_new = false;
                    }
                    "rad_to_deg" if next_is_lparen => {
                        out.push_str("THREE.MathUtils.radToDeg");
                        prev_was_new = false;
                    }
                    "deg_to_rad" if next_is_lparen => {
                        out.push_str("THREE.MathUtils.degToRad");
                        prev_was_new = false;
                    }
                    "lerp" if next_is_lparen => {
                        out.push_str("THREE.MathUtils.lerp");
                        prev_was_new = false;
                    }
                    "clamp" if next_is_lparen => {
                        out.push_str("THREE.MathUtils.clamp");
                        prev_was_new = false;
                    }
                    "new" => {
                        out.push_str("new");
                        prev_was_new = true;
                    }
                    _ => {
                        if members.contains(ident) {
                            out.push_str("this.");
                        }
                        out.push_str(ident);
                        prev_was_new = false;
                    }
                }
                prev_was_dot = false;
                prev_was_self_dot = false;
            }
            continue;
        }

        // 4. Multi-byte UTF-8 run outside strings
        if b >= 0x80 {
            let run_start = i;
            i += 1;
            while i < len && bytes[i] >= 0x80 {
                i += 1;
            }
            let chunk = &expr[run_start..i];
            if !prev_was_dot && members.contains(chunk) {
                out.push_str("this.");
            }
            out.push_str(chunk);
            prev_was_dot = false;
            prev_was_self = false;
            prev_was_self_dot = false;
            prev_was_new = false;
            continue;
        }

        // 5. Dot property access
        if b == b'.' {
            out.push('.');
            i += 1;
            prev_was_dot = true;
            prev_was_self_dot = prev_was_self;
            prev_was_self = false;
            prev_was_new = false;
            continue;
        }

        // 6. Bulk-copy ASCII numbers / operators / punctuation / whitespace
        let run_start = i;
        let mut has_non_ws = false;
        while i < len {
            let cb = bytes[i];
            if cb == b'"'
                || cb == b'\''
                || cb == b'#'
                || cb == b'.'
                || cb.is_ascii_alphabetic()
                || cb == b'_'
                || cb >= 0x80
            {
                break;
            }
            if !cb.is_ascii_whitespace() {
                has_non_ws = true;
            }
            i += 1;
        }
        out.push_str(&expr[run_start..i]);
        if has_non_ws {
            prev_was_dot = false;
            prev_was_self = false;
            prev_was_self_dot = false;
            prev_was_new = false;
        }
    }

    // Trim trailing ASCII whitespace written for this expression (e.g. before `# comment`)
    while out.len() > start_out_len && out.as_bytes()[out.len() - 1].is_ascii_whitespace() {
        out.pop();
    }
}

#[cfg(test)]
fn translate_expr(expr: &str, member_vars: &BTreeSet<String>) -> String {
    let mut members: HashSet<&str> = HashSet::with_capacity(member_vars.len() + 3);
    for var in member_vars {
        if var != "this" {
            members.insert(var.as_str());
        }
    }
    members.insert("velocity");
    members.insert("position");
    members.insert("rotation");

    let mut out = String::with_capacity(expr.len() + expr.len() / 4);
    translate_expr_into(expr, &members, &mut out);
    out
}

fn count_indent(line: &str) -> usize {
    let mut count = 0;
    for c in line.chars() {
        if c == ' ' {
            count += 1;
        } else if c == '\t' {
            count += 4;
        } else {
            break;
        }
    }
    count
}

fn sanitize_ident(name: &str) -> String {
    let clean: String = name
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { '_' })
        .collect();
    if clean.is_empty() {
        "Node".into()
    } else {
        clean
    }
}

fn sanitize_method_name(name: &str) -> String {
    let trimmed = name.trim_start_matches('_');
    if trimmed.is_empty() {
        "method".into()
    } else {
        trimmed.to_string()
    }
}

fn map_gd_type_to_ts(gd_type: Option<&str>) -> String {
    match gd_type {
        Some("float") | Some("int") => "number".into(),
        Some("bool") => "boolean".into(),
        Some("String") => "string".into(),
        Some("Vector3") => "THREE.Vector3".into(),
        Some("Vector2") => "THREE.Vector2".into(),
        Some("void") => "void".into(),
        Some("Array") => "any[]".into(),
        Some("Dictionary") => "Record<string, any>".into(),
        Some(other) => other.to_string(),
        None => "any".into(),
    }
}

fn default_for_ts_type(ts_type: &str) -> String {
    match ts_type {
        "number" => "0".into(),
        "boolean" => "false".into(),
        "string" => "\"\"".into(),
        "THREE.Vector3" => "new THREE.Vector3()".into(),
        "THREE.Vector2" => "new THREE.Vector2()".into(),
        "any[]" => "[]".into(),
        _ => "null".into(),
    }
}

fn format_ir_value_to_ts(val: &IrValue) -> String {
    match val {
        IrValue::Nil => "null".into(),
        IrValue::Bool(b) => b.to_string(),
        IrValue::I64(i) => i.to_string(),
        IrValue::F64(f) => {
            if f.fract() == 0.0 {
                format!("{f:.1}")
            } else {
                f.to_string()
            }
        }
        IrValue::String(s) => crate::js_string_literal(s),
        IrValue::Vec3(v) => format!("new THREE.Vector3({}, {}, {})", v[0], v[1], v[2]),
        IrValue::Vec2(v) => format!("new THREE.Vector2({}, {})", v[0], v[1]),
        _ => "null".into(),
    }
}

fn format_func_params(func: &GdFunctionDef) -> String {
    let mut params = Vec::new();
    if func.name == "_physics_process" || func.name == "_process" {
        params.push("delta: number".to_string());
        params.push("ctx: BehaviorContext".to_string());
    } else if func.name == "_ready" {
        params.push("ctx: BehaviorContext".to_string());
    } else {
        for p in &func.parameters {
            params.push(format!("{p}: any"));
        }
    }
    params.join(", ")
}

/// Generates the complete `src/scripts/behaviors.ts` module with contracts and all transpiled behaviors.
pub fn generate_behaviors_ts(
    scene: &IrScene,
    gd_scripts: &BTreeMap<NodeId, String>,
    ts_scripts: &BTreeMap<NodeId, String>,
    all_knobs: &[FeelSpecKnob],
) -> Result<String, ThreeJsError> {
    let mut ts = String::new();

    ts.push_str(
        "// Foreplay Game Engine TypeScript Behaviors & Component Bus\n\
        // Generated automatically by foreplay-threejs transpiler.\n\n\
        import * as THREE from 'three';\n\
        import { SignalBus } from '../signals';\n\
        import { FeelStore } from '../feel';\n\n\
        export interface InputState {\n\
            keysDown: Set<string>;\n\
            keysJustPressed: Set<string>;\n\
            isActionPressed(action: string): boolean;\n\
            isActionJustPressed(action: string): boolean;\n\
        }\n\n\
        export interface BehaviorContext {\n\
            nodeId: number;\n\
            object3d: THREE.Object3D;\n\
            scene: THREE.Scene;\n\
            camera: THREE.PerspectiveCamera;\n\
            signals: SignalBus;\n\
            feel: FeelStore;\n\
            input: InputState;\n\
            nodes: Map<number, THREE.Object3D | HTMLElement>;\n\
        }\n\n\
        export interface Behavior {\n\
            nodeId: number;\n\
            object3d: THREE.Object3D;\n\
            ctx?: BehaviorContext;\n\
            ready?(ctx: BehaviorContext): void;\n\
            physicsProcess?(delta: number, ctx: BehaviorContext): void;\n\
            process?(delta: number, ctx: BehaviorContext): void;\n\
            [key: string]: any;\n\
        }\n\n",
    );

    let mut class_registrations: Vec<(String, NodeId)> = Vec::new();

    // 1. Transpile GDScripts
    for (&node_id, gd_code) in gd_scripts {
        let node_name = scene
            .nodes
            .get(&node_id)
            .map(|n| n.name.as_str())
            .unwrap_or("Node");

        let class_ts = transpile_gdscript_to_ts(gd_code, node_name, node_id, all_knobs)?;
        ts.push_str(&class_ts);
        ts.push('\n');

        // Extract class name
        if let Some(line) = class_ts.lines().find(|l| l.starts_with("export class ")) {
            let cname = line["export class ".len()..]
                .split_whitespace()
                .next()
                .unwrap_or("Behavior");
            class_registrations.push((cname.to_string(), node_id));
        }
    }

    // 2. Include TypeScript scripts
    for (&node_id, ts_code) in ts_scripts {
        let node_name = scene
            .nodes
            .get(&node_id)
            .map(|n| n.name.as_str())
            .unwrap_or("Node");
        let class_name = format!("{}TsBehavior", sanitize_ident(node_name));

        if ts_code.contains("implements Behavior") || ts_code.contains("class ") {
            ts.push_str(ts_code);
            ts.push('\n');
            class_registrations.push((class_name, node_id));
        } else {
            // Wrap snippet in Behavior class
            ts.push_str(&format!(
                "export class {class_name} implements Behavior {{\n\
                \x20   nodeId: number = {};\n\
                \x20   object3d: THREE.Object3D;\n\
                \x20   ctx?: BehaviorContext;\n\
                \x20   constructor(nodeId: number, object3d: THREE.Object3D, _feel: FeelStore) {{\n\
                \x20       this.nodeId = nodeId;\n\
                \x20       this.object3d = object3d;\n\
                \x20   }}\n\
                \x20   physicsProcess(delta: number, ctx: BehaviorContext): void {{\n\
                \x20       {}\n\
                \x20   }}\n\
                }}\n\n",
                node_id.index,
                ts_code.trim()
            ));
            class_registrations.push((class_name, node_id));
        }
    }

    // Registration factory function
    ts.push_str(
        "export function registerBehaviors(\n\
        \x20   nodes: Map<number, THREE.Object3D | HTMLElement>,\n\
        \x20   _signals: SignalBus,\n\
        \x20   feel: FeelStore\n\
        ): Behavior[] {\n\
        \x20   const behaviors: Behavior[] = [];\n",
    );

    for (cname, node_id) in class_registrations {
        ts.push_str(&format!(
            "    const obj_{} = nodes.get({});\n\
            \x20   if (obj_{} && obj_{} instanceof THREE.Object3D) {{\n\
            \x20       const b = new {}({}, obj_{}, feel);\n\
            \x20       behaviors.push(b);\n\
            \x20   }}\n",
            node_id.index,
            node_id.index,
            node_id.index,
            node_id.index,
            cname,
            node_id.index,
            node_id.index
        ));
    }

    ts.push_str("    return behaviors;\n}\n");

    Ok(ts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpiles_skater_controller_gdscript_to_valid_typescript() {
        let gd_src = include_str!("../../../templates/godot-migration/skater_controller.gd");
        let node_id = NodeId::new(1, 1).unwrap();
        let knobs = vec![
            FeelSpecKnob {
                key: "max_speed".into(),
                intent: "Top speed".into(),
                unit: "m/s".into(),
                min: 0.0,
                max: 30.0,
                default_value: 14.5,
            },
            FeelSpecKnob {
                key: "ollie_impulse".into(),
                intent: "Ollie pop".into(),
                unit: "N".into(),
                min: 1.0,
                max: 15.0,
                default_value: 6.8,
            },
        ];

        let ts = transpile_gdscript_to_ts(gd_src, "Skater", node_id, &knobs).unwrap();
        assert!(ts.contains("export class SkaterController implements Behavior"));
        assert!(ts.contains("nodeId: number = 1;"));
        assert!(ts.contains("velocity: THREE.Vector3 = new THREE.Vector3();"));
        assert!(ts.contains("feel.subscribe(\"max_speed\", (val) => { this.max_speed = val; });"));
        assert!(ts.contains(
            "feel.subscribe(\"ollie_impulse\", (val) => { this.ollie_impulse = val; });"
        ));
        assert!(ts.contains("ready(ctx: BehaviorContext): void"));
        assert!(ts.contains("physicsProcess(delta: number, ctx: BehaviorContext): void"));
        assert!(ts.contains("on_trick_landed(trick_name: any, score: any): void"));
        assert!(ts.contains("isOnFloor()"));
        assert!(ts.contains("moveAndSlide("));
    }

    #[test]
    fn transpiles_platformer_2d_gdscript_logic() {
        let gd_src = include_str!("../../../templates/2d-platformer/player_2d.gd");
        let node_id = NodeId::new(2, 1).unwrap();
        let knobs = vec![];

        let ts = transpile_gdscript_to_ts(gd_src, "Player2D", node_id, &knobs).unwrap();
        assert!(ts.contains("export class Player2DController implements Behavior"));
        assert!(ts.contains("if (!this.isOnFloor())"));
        assert!(ts.contains("this.velocity.y += this.gravity * delta"));
        assert!(ts.contains("this.emitSignal(\"landed\")"));
    }

    fn build_bench_gdscript_module(num_funcs: usize) -> String {
        let mut s = String::with_capacity(num_funcs * 1400);
        s.push_str(
            "class_name BenchController\n\
             extends CharacterBody3D\n\
             @export var max_speed: float = 14.5\n\
             @export var gravity: float = 24.0\n\
             @export var jump_force: float = 8.5\n\
             @export var air_control: float = 0.4\n\
             @export var friction: float = 6.0\n\
             @export var accel: float = 18.0\n\
             @export var dash_speed: float = 28.0\n\
             @export var stamina: float = 100.0\n\
             @export var combo_mult: float = 1.5\n\
             @export var camera_tilt: float = 0.12\n\
             var is_dashing: bool = false\n\
             var air_timer: float = 0.0\n\
             var boost_meter: float = 0.0\n\
             var coyote_timer: float = 0.0\n\n",
        );
        for f in 0..num_funcs {
            s.push_str(&format!(
                "func _step_{f}(delta: float, target: Vector3) -> void:\n\
                 \x20   # Step {f} kinematic update with steering and clamping\n\
                 \x20   var desired = Vector3(target.x - position.x, 0.0, target.z - position.z)\n\
                 \x20   var flat = Vector2(velocity.x, velocity.z)\n\
                 \x20   if not is_on_floor() and air_timer < 2.0:\n\
                 \x20       velocity.y -= gravity * delta # apply gravity\n\
                 \x20       air_timer += delta\n\
                 \x20       coyote_timer = clamp(coyote_timer - delta, 0.0, 0.2)\n\
                 \x20   elif is_dashing or boost_meter > 0.5:\n\
                 \x20       velocity.x = lerp(velocity.x, desired.x * dash_speed, clamp(accel * delta, 0.0, 1.0))\n\
                 \x20       velocity.z = lerp(velocity.z, desired.z * dash_speed, clamp(accel * delta, 0.0, 1.0))\n\
                 \x20       stamina = clamp(stamina - 15.0 * delta, 0.0, 100.0)\n\
                 \x20   else:\n\
                 \x20       velocity.x = lerp(velocity.x, desired.x * max_speed, clamp(friction * delta, 0.0, 1.0))\n\
                 \x20       velocity.z = lerp(velocity.z, desired.z * max_speed, clamp(friction * delta, 0.0, 1.0))\n\
                 \x20       rotation.z = deg_to_rad(clamp(rad_to_deg(camera_tilt) * combo_mult, -15.0, 15.0))\n\
                 \x20   if is_on_floor() and not is_dashing and stamina > 10.0:\n\
                 \x20       velocity.y = jump_force\n\
                 \x20       self.emit_signal(\"jumped\", position, velocity)\n\
                 \x20       print(\"Step {f} jump ok\")\n\
                 \x20   for i in range(0, 4):\n\
                 \x20       boost_meter = clamp(boost_meter + air_control * delta, 0.0, 1.0)\n\
                 \x20   move_and_slide()\n\n"
            ));
        }
        s
    }

    #[test]
    fn bench_transpile_gdscript_throughput() {
        use std::hint::black_box;
        use std::time::Instant;

        let gd_src = build_bench_gdscript_module(16);
        let line_count = gd_src.lines().count();
        let node_id = NodeId::new(1, 1).unwrap();
        let knobs = vec![FeelSpecKnob {
            key: "max_speed".into(),
            intent: "Top speed".into(),
            unit: "m/s".into(),
            min: 0.0,
            max: 30.0,
            default_value: 14.5,
        }];

        // Warmup
        for _ in 0..5 {
            let out = transpile_gdscript_to_ts(black_box(&gd_src), "Bench", node_id, &knobs).unwrap();
            black_box(out);
        }

        let iters = 200u32;
        let t0 = Instant::now();
        let mut total_bytes = 0usize;
        for _ in 0..iters {
            let out = transpile_gdscript_to_ts(black_box(&gd_src), "Bench", node_id, &knobs).unwrap();
            total_bytes += out.len();
            black_box(out);
        }
        let elapsed = t0.elapsed();
        let us_per_mod = elapsed.as_secs_f64() * 1e6 / f64::from(iters);

        // Also benchmark single-pass token rewriter vs legacy repeated String::replace pass
        let mut member_vars = BTreeSet::new();
        for name in [
            "max_speed", "gravity", "jump_force", "air_control", "friction", "accel",
            "dash_speed", "stamina", "combo_mult", "camera_tilt", "is_dashing",
            "air_timer", "boost_meter", "coyote_timer", "is_grounded", "time_since_grounded",
        ] {
            member_vars.insert(name.to_string());
        }
        let mut member_lookup: HashSet<&str> =
            member_vars.iter().map(String::as_str).collect();
        member_lookup.insert("velocity");
        member_lookup.insert("position");
        member_lookup.insert("rotation");

        let exprs = [
            "lerp(velocity.x, desired.x * dash_speed, clamp(accel * delta, 0.0, 1.0)) # steer",
            "not is_on_floor() and air_timer < 2.0 or boost_meter > 0.5",
            "Vector3(target.x - position.x, jump_force, target.z - position.z)",
            "deg_to_rad(clamp(rad_to_deg(camera_tilt) * combo_mult, -15.0, 15.0))",
            "self.velocity.y = lerp(velocity.y, -gravity * delta, air_control)",
            "Vector2(velocity.x, velocity.z) # horizontal",
        ];

        // Verify exact semantic equivalence on ASCII expressions before timing
        for &e in &exprs {
            assert_eq!(
                translate_expr(e, &member_vars),
                translate_expr_legacy_multipass(e, &member_vars),
                "single-pass rewriter diverged on ASCII expr: {e}"
            );
        }

        let expr_iters = 5_000u32;
        let t1 = Instant::now();
        let mut single_bytes = 0usize;
        let mut scratch = String::with_capacity(256);
        for _ in 0..expr_iters {
            for &e in &exprs {
                scratch.clear();
                translate_expr_into(black_box(e), black_box(&member_lookup), &mut scratch);
                single_bytes += scratch.len();
                black_box(scratch.as_str());
            }
        }
        let single_elapsed = t1.elapsed();
        let ns_single =
            single_elapsed.as_secs_f64() * 1e9 / (f64::from(expr_iters) * exprs.len() as f64);

        let t2 = Instant::now();
        let mut multi_bytes = 0usize;
        for _ in 0..expr_iters {
            for &e in &exprs {
                let out = translate_expr_legacy_multipass(black_box(e), black_box(&member_vars));
                multi_bytes += out.len();
                black_box(out);
            }
        }
        let multi_elapsed = t2.elapsed();
        let ns_multi =
            multi_elapsed.as_secs_f64() * 1e9 / (f64::from(expr_iters) * exprs.len() as f64);

        println!(
            "[BENCH] lines={} full_module={:.2} us/iter ({} bytes) | single_pass={:.1} ns/expr ({} bytes) vs multi_pass={:.1} ns/expr ({} bytes) => {:.2}x speedup",
            line_count,
            us_per_mod,
            total_bytes / iters as usize,
            ns_single,
            single_bytes,
            ns_multi,
            multi_bytes,
            ns_multi / ns_single.max(1e-9),
        );
    }

    fn translate_expr_legacy_multipass(expr: &str, member_vars: &BTreeSet<String>) -> String {
        fn replace_word_legacy(text: &str, word: &str, replacement: &str) -> String {
            let mut result = String::new();
            let bytes = text.as_bytes();
            let mut i = 0;
            while i < bytes.len() {
                if text[i..].starts_with(word) {
                    let before_ok = i == 0 || !(bytes[i - 1] as char).is_alphanumeric() && bytes[i - 1] != b'_';
                    let end_idx = i + word.len();
                    let after_ok = end_idx == bytes.len()
                        || !(bytes[end_idx] as char).is_alphanumeric() && bytes[end_idx] != b'_';
                    let preceded_by_dot = i > 0 && bytes[i - 1] == b'.';
                    if before_ok && after_ok && !preceded_by_dot {
                        result.push_str(replacement);
                        i += word.len();
                        continue;
                    }
                }
                result.push(bytes[i] as char);
                i += 1;
            }
            result
        }

        let mut s = expr.to_string();
        if let Some(idx) = s.find('#') {
            s.truncate(idx);
            s = s.trim().to_string();
        }
        s = s.replace(" not ", " !");
        if s.starts_with("not ") {
            s = format!("!{}", &s[4..]);
        }
        s = s.replace(" and ", " && ");
        s = s.replace(" or ", " || ");
        s = s.replace("self", "this");
        s = s.replace("is_on_floor()", "this.isOnFloor()");
        s = s.replace("Vector3(", "new THREE.Vector3(");
        s = s.replace("Vector2(", "new THREE.Vector2(");
        s = s.replace("rad_to_deg(", "THREE.MathUtils.radToDeg(");
        s = s.replace("deg_to_rad(", "THREE.MathUtils.degToRad(");
        s = s.replace("lerp(", "THREE.MathUtils.lerp(");
        s = s.replace("clamp(", "THREE.MathUtils.clamp(");
        for var in member_vars {
            s = replace_word_legacy(&s, var, &format!("this.{var}"));
        }
        s = replace_word_legacy(&s, "velocity", "this.velocity");
        s = replace_word_legacy(&s, "position", "this.position");
        s = replace_word_legacy(&s, "rotation", "this.rotation");
        s = s.replace("this.this.", "this.");
        s
    }

    #[test]
    fn transpiles_utf8_and_preserves_string_literals_verbatim() {
        let gd_src = r#"class_name Utf8SafeController
extends CharacterBody3D

@export var label: String = "color #ff00ff and self Vector3(1,2,3) héllo 日本語 🚀"
var speed: float = 12.0

func _ready() -> void:
    print("color #ff00ff and self Vector3(1,2,3) héllo 日本語 🚀") # real comment with 🚀
    var escaped = "quoted \" and or self #not_comment 日本語 🚀" # trailing comment
    var single_q = 'single #abcdef or not Vector2(1,2) héllo'
    var myself = 1
    if not is_on_floor() and self.velocity.y < 0.0: # airborne check
        print(Vector3(1, 2, 3))
        velocity.x = lerp(velocity.x, speed, 0.5)
        emit_signal("tag", "color #ff00ff and self Vector3(1,2,3) héllo 日本語 🚀", Vector3(0, 1, 0))
"#;
        let node_id = NodeId::new(7, 1).unwrap();
        let ts = transpile_gdscript_to_ts(gd_src, "Utf8Node", node_id, &[])
            .expect("UTF-8 GDScript transpilation must succeed without panic");

        // String literal preserved verbatim in both field default and body statements
        let needle = "\"color #ff00ff and self Vector3(1,2,3) héllo 日本語 🚀\"";
        assert!(
            ts.contains(&format!("console.log({needle});")),
            "print string literal was corrupted or truncated:\n{ts}"
        );
        assert!(
            ts.contains("let escaped = \"quoted \\\" and or self #not_comment 日本語 🚀\";"),
            "escaped quote string literal was corrupted:\n{ts}"
        );
        assert!(
            ts.contains("let single_q = 'single #abcdef or not Vector2(1,2) héllo';"),
            "single-quoted string literal was corrupted:\n{ts}"
        );
        // Real comments stripped
        assert!(!ts.contains("real comment"));
        assert!(!ts.contains("trailing comment"));
        assert!(!ts.contains("airborne check"));
        // Identifier `myself` must NOT be corrupted into `mythis`
        assert!(ts.contains("let myself = 1;"), "myself corrupted:\n{ts}");
        assert!(!ts.contains("mythis"));
        // Outer call parens preserved around nested Vector3(...)
        assert!(
            ts.contains("console.log(new THREE.Vector3(1, 2, 3));"),
            "nested call parens mangled:\n{ts}"
        );
        // Real code outside strings properly rewritten
        assert!(ts.contains("if (!this.isOnFloor() && this.velocity.y < 0.0) {"));
        assert!(ts.contains("this.velocity.x = THREE.MathUtils.lerp(this.velocity.x, this.speed, 0.5);"));
        assert!(ts.contains(&format!(
            "this.emitSignal(\"tag\", {needle}, new THREE.Vector3(0, 1, 0));"
        )));
        // No Rust Debug `\u{...}` escapes emitted
        assert!(!ts.contains("\\u{"));
    }

    #[test]
    fn rewrites_self_qualified_builtin_without_touching_other_receivers() {
        let members = BTreeSet::new();
        assert_eq!(translate_expr("self.is_on_floor()", &members), "this.isOnFloor()");
        assert_eq!(
            translate_expr("not self.is_on_floor()", &members),
            "!this.isOnFloor()"
        );
        assert_eq!(
            translate_expr("self . is_on_floor()", &members),
            "this . isOnFloor()"
        );
        assert_eq!(
            translate_expr("other.is_on_floor()", &members),
            "other.is_on_floor()"
        );
        assert_eq!(
            translate_expr("self.body.is_on_floor()", &members),
            "this.body.is_on_floor()"
        );
        assert_eq!(
            translate_expr("foo.self.is_on_floor()", &members),
            "foo.self.is_on_floor()"
        );
    }
}
