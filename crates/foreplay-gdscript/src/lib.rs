//! GDScript-to-IR compatibility front-end (Track D RustPorts `[mechanical]` wave).
//! Allows existing Godot 4 `.tscn` + `.gd` projects to open directly in Foreplay without a second VM.
//!
//! Mirrors `GDScriptParser` (`modules/gdscript/gdscript_parser.cpp`).

pub mod builtins_catalog;
pub mod callable;
pub mod coroutines;
pub mod lsp;
pub mod types;
pub mod vm;

pub use builtins_catalog::{
    GdBuiltinDoc, MAX_ARRAY_RESIZE_LEN, MAX_STRING_REPEAT_BYTES, builtin_catalog,
};
pub use callable::GdCallable;
pub use coroutines::{
    AwaitTarget, CoroutineId, GdCoroutineFrame, GdCoroutineOutcome, GdStackFrame,
};
pub use lsp::{
    GdCompletionItem, GdCompletionKind, GdDiagnostic, GdDiagnosticSeverity, GdDocumentAnalysis,
    GdHoverInfo, GdLocation, GdLspAnalyzer, GdParameterInfo, GdPosition, GdRange, GdSemanticToken,
    GdSemanticTokenModifier, GdSemanticTokenType, GdSignatureHelp, GdSignatureInfo, GdSymbol,
    GdSymbolKind, GdSymbolRef, encode_semantic_tokens_delta,
};
pub use types::{GdType, type_string, typeof_code};
pub use vm::{
    AssignOp, AssignTarget, BinOp, Expr, FnResourceResolver, FunctionAst, GdPattern,
    GdResourceResolver, GdSignalConnection, GdVm, MAX_CALL_DEPTH, MAX_PARSE_DEPTH,
    MapResourceResolver, MatchArm, Stmt, UnaryOp, VmError, VmExecutionResult,
};

use foreplay_ir::{FeelSpecKnob, IrValue};
use serde::{Deserialize, Serialize};

/// Extracted `@export` metadata from a `.gd` script header.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct GdExportMetadata {
    pub class_name: Option<String>,
    pub extends: String,
    pub knobs: Vec<FeelSpecKnob>,
}

/// Numeric range specification for an exported variable, extracted from `@export_range(min, max[, step])`.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct GdRangeHint {
    pub min: f64,
    pub max: f64,
    pub step: Option<f64>,
}

/// Typed inspector hint extracted from Godot 4 `@export_*` annotations.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub enum GdExportHint {
    Range(GdRangeHint),
    /// `@export_enum("Idle", "Run:2", "Jump:4")` -> `(label, optional_explicit_value)`.
    Enum(Vec<(String, Option<i64>)>),
    /// `@export_flags("Fire", "Water:2", "Earth:4")` -> `(label, optional_bit_value)`.
    Flags(Vec<(String, Option<u64>)>),
    /// `@export_file` or `@export_file("*.tscn", "*.tres")`.
    File {
        filters: Vec<String>,
    },
    /// `@export_dir`.
    Dir,
    /// `@export_multiline`.
    Multiline,
}

/// An exported variable declared with `@export`, `@export_range`, `@export_enum`,
/// `@export_flags`, `@export_file`, or `@export_dir`.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct GdExportVar {
    pub name: String,
    pub type_hint: Option<String>,
    pub default_value: Option<IrValue>,
    pub range_hint: Option<GdRangeHint>,
    #[serde(default)]
    pub export_hint: Option<GdExportHint>,
}

/// A deferred `@onready var` declaration evaluated immediately before `_ready()`.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct GdOnreadyVar {
    pub name: String,
    pub type_hint: Option<String>,
    pub init_expr: String,
}

/// A `const` declaration with explicit or inferred static `GdType`.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct GdConstDef {
    pub name: String,
    pub type_hint: Option<String>,
    pub inferred_type: GdType,
    pub value: IrValue,
}

/// A signal declaration declared with `signal <name>(...)`.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct GdSignalDef {
    pub name: String,
    pub parameters: Vec<String>,
}

/// A function declaration declared with `[static] func <name>(...) -> ReturnType:`.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct GdFunctionDef {
    pub name: String,
    pub parameters: Vec<String>,
    pub return_type: Option<String>,
    pub is_lifecycle: bool,
    #[serde(default)]
    pub is_static: bool,
}

/// Complete structural model of a parsed GDScript file.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct GdScriptModule {
    pub class_name: Option<String>,
    pub extends: String,
    #[serde(default)]
    pub icon_path: Option<String>,
    pub exports: Vec<GdExportVar>,
    #[serde(default)]
    pub onready_vars: Vec<GdOnreadyVar>,
    #[serde(default)]
    pub constants: Vec<GdConstDef>,
    pub feel_knobs: Vec<FeelSpecKnob>,
    pub signals: Vec<GdSignalDef>,
    pub functions: Vec<GdFunctionDef>,
}

impl GdScriptModule {
    pub fn export_metadata(&self) -> GdExportMetadata {
        GdExportMetadata {
            class_name: self.class_name.clone(),
            extends: self.extends.clone(),
            knobs: self.feel_knobs.clone(),
        }
    }
}

/// Errors occurring during GDScript header and signature parsing.
#[derive(Clone, PartialEq, Eq, Debug, thiserror::Error)]
pub enum GdParseError {
    #[error("syntax error at line {line}: {message}")]
    SyntaxError { line: usize, message: String },
    #[error("invalid number '{literal}' at line {line}")]
    InvalidNumber { line: usize, literal: String },
}

/// Parses Godot 4 GDScript source code into a `GdScriptModule`.
///
/// Mirrors `GDScriptParser::parse` header and declaration extraction.
pub fn parse_gdscript(source: &str) -> Result<GdScriptModule, GdParseError> {
    let mut class_name: Option<String> = None;
    let mut extends = String::from("Node");
    let mut icon_path: Option<String> = None;
    let mut exports: Vec<GdExportVar> = Vec::new();
    let mut onready_vars: Vec<GdOnreadyVar> = Vec::new();
    let mut constants: Vec<GdConstDef> = Vec::new();
    let mut feel_knobs: Vec<FeelSpecKnob> = Vec::new();
    let mut signals: Vec<GdSignalDef> = Vec::new();
    let mut functions: Vec<GdFunctionDef> = Vec::new();

    let lines: Vec<&str> = source.lines().collect();
    let mut i = 0;
    let mut pending_hint: Option<GdExportHint> = None;
    let mut pending_export = false;
    let mut pending_onready = false;

    while i < lines.len() {
        let raw_line = lines[i];
        let line_num = i + 1;
        let indent = raw_line.len() - raw_line.trim_start().len();
        let line = strip_comments(raw_line).trim();

        if line.is_empty() {
            i += 1;
            continue;
        }

        // Only top-level declarations affect module structure
        if indent > 0 {
            i += 1;
            continue;
        }

        // 1. @icon("res://...")
        if let Some(rest) = line.strip_prefix("@icon(") {
            let close = rest.rfind(')').ok_or_else(|| GdParseError::SyntaxError {
                line: line_num,
                message: "unclosed @icon(".into(),
            })?;
            let path = rest[..close].trim().trim_matches('"').trim_matches('\'');
            if !path.is_empty() {
                icon_path = Some(path.to_string());
            }
            i += 1;
            continue;
        }

        // 2. class_name <Ident>
        if let Some(rest) = line.strip_prefix("class_name")
            && rest.chars().next().is_none_or(char::is_whitespace)
        {
            let name = rest.trim();
            if !name.is_empty() {
                class_name = Some(name.to_string());
            }
            pending_hint = None;
            pending_export = false;
            pending_onready = false;
            i += 1;
            continue;
        }

        // 3. extends <Ident>
        if let Some(rest) = line.strip_prefix("extends")
            && rest.chars().next().is_none_or(char::is_whitespace)
        {
            let base = rest.trim().trim_matches('"').trim_matches('\'');
            if !base.is_empty() {
                extends = base.to_string();
            }
            pending_hint = None;
            pending_export = false;
            pending_onready = false;
            i += 1;
            continue;
        }

        // 4. @onready annotation (inline or standalone)
        if line == "@onready" {
            pending_onready = true;
            i += 1;
            continue;
        }
        if let Some(rest) = line.strip_prefix("@onready ") {
            let trimmed = rest.trim();
            if let Some(var_decl) = trimmed.strip_prefix("var ") {
                let onready = parse_onready_declaration(var_decl, line_num)?;
                onready_vars.push(onready);
            }
            pending_onready = false;
            pending_hint = None;
            pending_export = false;
            i += 1;
            continue;
        }

        // 5. @export_range(...)
        if let Some(rest) = line.strip_prefix("@export_range(") {
            let close_paren = rest.find(')').ok_or_else(|| GdParseError::SyntaxError {
                line: line_num,
                message: "unclosed @export_range(".into(),
            })?;
            let range_args = &rest[..close_paren];
            let range = parse_range_args(range_args, line_num)?;
            let hint = GdExportHint::Range(range);

            let remaining = rest[close_paren + 1..].trim();
            if let Some(var_decl) = remaining.strip_prefix("var ") {
                let export_var = parse_var_declaration(var_decl, Some(hint), line_num)?;
                if let Some(knob) = build_feel_knob(&export_var) {
                    feel_knobs.push(knob);
                }
                exports.push(export_var);
                pending_hint = None;
                pending_export = false;
            } else {
                pending_hint = Some(hint);
                pending_export = true;
            }
            i += 1;
            continue;
        }

        // 6. @export_enum(...)
        if let Some(rest) = line.strip_prefix("@export_enum(") {
            let close_paren =
                find_closing_paren(rest).ok_or_else(|| GdParseError::SyntaxError {
                    line: line_num,
                    message: "unclosed @export_enum(".into(),
                })?;
            let entries = parse_enum_hint_args(&rest[..close_paren], line_num)?;
            let hint = GdExportHint::Enum(entries);
            let remaining = rest[close_paren + 1..].trim();
            if let Some(var_decl) = remaining.strip_prefix("var ") {
                let export_var = parse_var_declaration(var_decl, Some(hint), line_num)?;
                exports.push(export_var);
                pending_hint = None;
                pending_export = false;
            } else {
                pending_hint = Some(hint);
                pending_export = true;
            }
            i += 1;
            continue;
        }

        // 7. @export_flags(...)
        if let Some(rest) = line.strip_prefix("@export_flags(") {
            let close_paren =
                find_closing_paren(rest).ok_or_else(|| GdParseError::SyntaxError {
                    line: line_num,
                    message: "unclosed @export_flags(".into(),
                })?;
            let entries = parse_flags_hint_args(&rest[..close_paren], line_num)?;
            let hint = GdExportHint::Flags(entries);
            let remaining = rest[close_paren + 1..].trim();
            if let Some(var_decl) = remaining.strip_prefix("var ") {
                let export_var = parse_var_declaration(var_decl, Some(hint), line_num)?;
                exports.push(export_var);
                pending_hint = None;
                pending_export = false;
            } else {
                pending_hint = Some(hint);
                pending_export = true;
            }
            i += 1;
            continue;
        }

        // 8. @export_file[(filters...)]
        if line == "@export_file"
            || line.starts_with("@export_file(")
            || line.starts_with("@export_file ")
        {
            let rest = &line["@export_file".len()..];
            let (filters, remaining) = if let Some(after_open) = rest.strip_prefix('(') {
                let close_paren =
                    find_closing_paren(after_open).ok_or_else(|| GdParseError::SyntaxError {
                        line: line_num,
                        message: "unclosed @export_file(".into(),
                    })?;
                let filters = parse_string_list_args(&after_open[..close_paren]);
                (filters, after_open[close_paren + 1..].trim())
            } else {
                (Vec::new(), rest.trim())
            };
            let hint = GdExportHint::File { filters };
            if let Some(var_decl) = remaining.strip_prefix("var ") {
                let export_var = parse_var_declaration(var_decl, Some(hint), line_num)?;
                exports.push(export_var);
                pending_hint = None;
                pending_export = false;
            } else {
                pending_hint = Some(hint);
                pending_export = true;
            }
            i += 1;
            continue;
        }

        // 9. @export_dir
        if line == "@export_dir" || line.starts_with("@export_dir ") {
            let remaining = line["@export_dir".len()..].trim();
            let hint = GdExportHint::Dir;
            if let Some(var_decl) = remaining.strip_prefix("var ") {
                let export_var = parse_var_declaration(var_decl, Some(hint), line_num)?;
                exports.push(export_var);
                pending_hint = None;
                pending_export = false;
            } else {
                pending_hint = Some(hint);
                pending_export = true;
            }
            i += 1;
            continue;
        }

        // 10. @export_multiline
        if line == "@export_multiline" || line.starts_with("@export_multiline ") {
            let remaining = line["@export_multiline".len()..].trim();
            let hint = GdExportHint::Multiline;
            if let Some(var_decl) = remaining.strip_prefix("var ") {
                let export_var = parse_var_declaration(var_decl, Some(hint), line_num)?;
                exports.push(export_var);
                pending_hint = None;
                pending_export = false;
            } else {
                pending_hint = Some(hint);
                pending_export = true;
            }
            i += 1;
            continue;
        }

        // 11. Standalone @export decorator
        if line == "@export" {
            pending_export = true;
            i += 1;
            continue;
        }

        // Combined `@export var ...` on same line
        if let Some(rest) = line.strip_prefix("@export ") {
            let trimmed = rest.trim();
            if let Some(var_decl) = trimmed.strip_prefix("var ") {
                let export_var = parse_var_declaration(var_decl, None, line_num)?;
                exports.push(export_var);
            }
            pending_export = false;
            pending_hint = None;
            i += 1;
            continue;
        }

        // 12. `var ...` declaration with pending decorator
        if let Some(rest) = line.strip_prefix("var ") {
            if pending_onready {
                let onready = parse_onready_declaration(rest.trim(), line_num)?;
                onready_vars.push(onready);
                pending_onready = false;
                pending_hint = None;
                pending_export = false;
            } else if pending_hint.is_some() || pending_export {
                let hint = pending_hint.take();
                let export_var = parse_var_declaration(rest.trim(), hint, line_num)?;
                if let Some(knob) = build_feel_knob(&export_var) {
                    feel_knobs.push(knob);
                }
                exports.push(export_var);
                pending_export = false;
            }
            i += 1;
            continue;
        }

        // Reset pending decorators if line is not a var declaration
        pending_hint = None;
        pending_export = false;
        pending_onready = false;

        // 13. `const <NAME>[: Type] = <value>` (with automatic type inference)
        if let Some(rest) = line.strip_prefix("const")
            && rest.chars().next().is_none_or(char::is_whitespace)
        {
            let cdef = parse_const_declaration(rest.trim(), line_num)?;
            constants.push(cdef);
            i += 1;
            continue;
        }

        // 14. `signal <name>(...)` or `signal <name>`
        if let Some(rest) = line.strip_prefix("signal")
            && rest.chars().next().is_none_or(char::is_whitespace)
        {
            let sig_decl = rest.trim();
            let sig = parse_signal_declaration(sig_decl)?;
            signals.push(sig);
            i += 1;
            continue;
        }

        // 15. `static func <name>(...) -> Type:`
        if let Some(rest) = line.strip_prefix("static")
            && rest.chars().next().is_some_and(char::is_whitespace)
        {
            let after_static = rest.trim();
            if let Some(func_rest) = after_static.strip_prefix("func")
                && func_rest.chars().next().is_none_or(char::is_whitespace)
            {
                let mut func = parse_func_declaration(func_rest.trim())?;
                func.is_static = true;
                functions.push(func);
                i += 1;
                continue;
            }
        }

        // 16. `func <name>(...) -> Type:`
        if let Some(rest) = line.strip_prefix("func")
            && rest.chars().next().is_none_or(char::is_whitespace)
        {
            let func_decl = rest.trim();
            let func = parse_func_declaration(func_decl)?;
            functions.push(func);
            i += 1;
            continue;
        }

        i += 1;
    }

    Ok(GdScriptModule {
        class_name,
        extends,
        icon_path,
        exports,
        onready_vars,
        constants,
        feel_knobs,
        signals,
        functions,
    })
}

fn find_closing_paren(s: &str) -> Option<usize> {
    let mut depth = 0usize;
    let mut in_quote = false;
    let mut quote_char = '"';
    let bytes = s.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if (b == b'"' || b == b'\'') && (idx == 0 || bytes[idx - 1] != b'\\') {
            if !in_quote {
                in_quote = true;
                quote_char = b as char;
            } else if b as char == quote_char {
                in_quote = false;
            }
        } else if !in_quote {
            match b {
                b'(' => depth += 1,
                b')' => {
                    if depth == 0 {
                        return Some(idx);
                    }
                    depth -= 1;
                }
                _ => {}
            }
        }
    }
    None
}

fn parse_string_list_args(args_str: &str) -> Vec<String> {
    let mut items = Vec::new();
    let mut in_quote = false;
    let mut quote_char = '"';
    let mut start = 0usize;
    let bytes = args_str.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if (b == b'"' || b == b'\'') && (idx == 0 || bytes[idx - 1] != b'\\') {
            if !in_quote {
                in_quote = true;
                quote_char = b as char;
            } else if b as char == quote_char {
                in_quote = false;
            }
        } else if !in_quote && b == b',' {
            let item = args_str[start..idx]
                .trim()
                .trim_matches('"')
                .trim_matches('\'');
            if !item.is_empty() {
                items.push(item.to_string());
            }
            start = idx + 1;
        }
    }
    if start <= args_str.len() {
        let item = args_str[start..]
            .trim()
            .trim_matches('"')
            .trim_matches('\'');
        if !item.is_empty() {
            items.push(item.to_string());
        }
    }
    items
}

fn parse_enum_hint_args(
    args_str: &str,
    line_num: usize,
) -> Result<Vec<(String, Option<i64>)>, GdParseError> {
    let raw_items = parse_string_list_args(args_str);
    if raw_items.is_empty() {
        return Err(GdParseError::SyntaxError {
            line: line_num,
            message: "@export_enum requires at least one entry".into(),
        });
    }
    let mut entries = Vec::with_capacity(raw_items.len());
    for item in raw_items {
        if let Some(colon) = item.find(':') {
            let label = item[..colon].trim().to_string();
            let val_str = item[colon + 1..].trim();
            let val = val_str
                .parse::<i64>()
                .map_err(|_| GdParseError::InvalidNumber {
                    line: line_num,
                    literal: val_str.to_string(),
                })?;
            entries.push((label, Some(val)));
        } else {
            entries.push((item, None));
        }
    }
    Ok(entries)
}

fn parse_flags_hint_args(
    args_str: &str,
    line_num: usize,
) -> Result<Vec<(String, Option<u64>)>, GdParseError> {
    let raw_items = parse_string_list_args(args_str);
    if raw_items.is_empty() {
        return Err(GdParseError::SyntaxError {
            line: line_num,
            message: "@export_flags requires at least one flag name".into(),
        });
    }
    let mut entries = Vec::with_capacity(raw_items.len());
    for item in raw_items {
        if let Some(colon) = item.find(':') {
            let label = item[..colon].trim().to_string();
            let val_str = item[colon + 1..].trim();
            let val = val_str
                .parse::<u64>()
                .map_err(|_| GdParseError::InvalidNumber {
                    line: line_num,
                    literal: val_str.to_string(),
                })?;
            entries.push((label, Some(val)));
        } else {
            entries.push((item, None));
        }
    }
    Ok(entries)
}

fn parse_onready_declaration(var_str: &str, line_num: usize) -> Result<GdOnreadyVar, GdParseError> {
    let (lhs, rhs) = split_decl_equals(var_str).ok_or_else(|| GdParseError::SyntaxError {
        line: line_num,
        message: format!("@onready var requires an initializer: '{var_str}'"),
    })?;
    let (name, type_hint) = split_decl_name_type(lhs);
    if name.is_empty() {
        return Err(GdParseError::SyntaxError {
            line: line_num,
            message: format!("malformed @onready var: '{var_str}'"),
        });
    }
    Ok(GdOnreadyVar {
        name,
        type_hint,
        init_expr: rhs.trim().to_string(),
    })
}

fn parse_const_declaration(const_str: &str, line_num: usize) -> Result<GdConstDef, GdParseError> {
    let (lhs, rhs) = split_decl_equals(const_str).ok_or_else(|| GdParseError::SyntaxError {
        line: line_num,
        message: format!("const declaration requires '=' initializer: '{const_str}'"),
    })?;
    let (name, type_hint) = split_decl_name_type(lhs);
    if name.is_empty() {
        return Err(GdParseError::SyntaxError {
            line: line_num,
            message: format!("malformed const declaration: '{const_str}'"),
        });
    }
    let raw_val = parse_simple_gd_value(rhs.trim(), line_num)?;
    let (inferred_type, final_val) = if let Some(ref hint) = type_hint {
        let ty = GdType::parse(hint);
        let coerced = ty.coerce_value(raw_val.clone()).unwrap_or(raw_val);
        (ty, coerced)
    } else {
        let inferred = GdType::infer_from_value(&raw_val);
        (inferred, raw_val)
    };
    Ok(GdConstDef {
        name,
        type_hint,
        inferred_type,
        value: final_val,
    })
}

/// Split `name[: Type] = rhs` or `name := rhs` outside quotes/brackets.
fn split_decl_equals(decl: &str) -> Option<(&str, &str)> {
    let bytes = decl.as_bytes();
    let mut depth = 0usize;
    let mut in_quote = false;
    let mut quote_char = '"';
    for (idx, &b) in bytes.iter().enumerate() {
        if (b == b'"' || b == b'\'') && (idx == 0 || bytes[idx - 1] != b'\\') {
            if !in_quote {
                in_quote = true;
                quote_char = b as char;
            } else if b as char == quote_char {
                in_quote = false;
            }
        } else if !in_quote {
            match b {
                b'(' | b'[' | b'{' => depth += 1,
                b')' | b']' | b'}' => depth = depth.saturating_sub(1),
                b'=' if depth == 0 => {
                    // Handle `:=` type-inference assignment by stripping the `:` off the lhs
                    let lhs = if idx > 0 && bytes[idx - 1] == b':' {
                        decl[..idx - 1].trim()
                    } else {
                        decl[..idx].trim()
                    };
                    let rhs = decl[idx + 1..].trim();
                    return Some((lhs, rhs));
                }
                _ => {}
            }
        }
    }
    None
}

fn split_decl_name_type(lhs: &str) -> (String, Option<String>) {
    if let Some(idx) = lhs.find(':') {
        let name = lhs[..idx].trim().to_string();
        let hint = lhs[idx + 1..].trim();
        let type_hint = if hint.is_empty() {
            None
        } else {
            Some(hint.to_string())
        };
        (name, type_hint)
    } else {
        (lhs.trim().to_string(), None)
    }
}

fn strip_comments(line: &str) -> &str {
    let mut in_quote = false;
    let mut quote_char = '"';
    let bytes = line.as_bytes();

    for (idx, &b) in bytes.iter().enumerate() {
        if (b == b'"' || b == b'\'') && (idx == 0 || bytes[idx - 1] != b'\\') {
            if !in_quote {
                in_quote = true;
                quote_char = b as char;
            } else if b as char == quote_char {
                in_quote = false;
            }
        } else if b == b'#' && !in_quote {
            return &line[..idx];
        }
    }
    line
}

fn parse_range_args(args_str: &str, line_num: usize) -> Result<GdRangeHint, GdParseError> {
    let parts: Vec<&str> = args_str.split(',').map(|s| s.trim()).collect();
    if parts.len() < 2 {
        return Err(GdParseError::SyntaxError {
            line: line_num,
            message: format!("@export_range requires at least min and max, got '{args_str}'"),
        });
    }

    let min = parts[0]
        .parse::<f64>()
        .map_err(|_| GdParseError::InvalidNumber {
            line: line_num,
            literal: parts[0].to_string(),
        })?;
    let max = parts[1]
        .parse::<f64>()
        .map_err(|_| GdParseError::InvalidNumber {
            line: line_num,
            literal: parts[1].to_string(),
        })?;
    let step = if parts.len() >= 3 {
        // Ignore optional Godot 4 range flags like `"or_greater"`, `"suffix:m/s"`
        parts[2].parse::<f64>().ok()
    } else {
        None
    };

    Ok(GdRangeHint { min, max, step })
}

fn parse_var_declaration(
    var_str: &str,
    export_hint: Option<GdExportHint>,
    line_num: usize,
) -> Result<GdExportVar, GdParseError> {
    let (name_part, default_part) = if let Some((lhs, rhs)) = split_decl_equals(var_str) {
        (lhs, Some(rhs))
    } else {
        (var_str.trim(), None)
    };

    let (name, mut type_hint) = split_decl_name_type(name_part);

    let default_value = if let Some(raw_val) = default_part {
        Some(parse_simple_gd_value(raw_val, line_num)?)
    } else {
        None
    };

    // Infer type hint when `:=` was used
    if type_hint.is_none()
        && var_str.contains(":=")
        && let Some(ref val) = default_value
    {
        let inferred = GdType::infer_from_value(val);
        if inferred != GdType::Any {
            type_hint = Some(inferred.display_name());
        }
    }

    let range_hint = match &export_hint {
        Some(GdExportHint::Range(r)) => Some(r.clone()),
        _ => None,
    };

    Ok(GdExportVar {
        name,
        type_hint,
        default_value,
        range_hint,
        export_hint,
    })
}

fn build_feel_knob(export_var: &GdExportVar) -> Option<FeelSpecKnob> {
    let range = export_var.range_hint.as_ref()?;
    let default_val = match &export_var.default_value {
        Some(IrValue::F64(v)) => *v,
        Some(IrValue::I64(v)) => *v as f64,
        _ => range.min,
    };

    Some(FeelSpecKnob {
        key: export_var.name.clone(),
        intent: export_var.name.clone(),
        unit: String::new(),
        min: range.min,
        max: range.max,
        default_value: default_val,
    })
}

fn parse_simple_gd_value(val_str: &str, line_num: usize) -> Result<IrValue, GdParseError> {
    parse_simple_gd_value_depth(val_str, line_num, 0)
}

fn parse_simple_gd_value_depth(
    val_str: &str,
    line_num: usize,
    depth: usize,
) -> Result<IrValue, GdParseError> {
    if depth > MAX_PARSE_DEPTH {
        return Err(GdParseError::SyntaxError {
            line: line_num,
            message: format!("maximum parse nesting depth ({MAX_PARSE_DEPTH}) exceeded"),
        });
    }
    let s = val_str.trim();
    if s == "true" {
        return Ok(IrValue::Bool(true));
    }
    if s == "false" {
        return Ok(IrValue::Bool(false));
    }
    if s == "null" {
        return Ok(IrValue::Nil);
    }

    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
    {
        let inner = &s[1..s.len() - 1];
        return Ok(IrValue::String(inner.to_string()));
    }

    if s.starts_with("Vector3(") && s.ends_with(')') {
        let inner = &s["Vector3(".len()..s.len() - 1];
        let mut nums = Vec::new();
        for p in inner.split(',') {
            nums.push(
                p.trim()
                    .parse::<f32>()
                    .map_err(|_| GdParseError::InvalidNumber {
                        line: line_num,
                        literal: p.trim().to_string(),
                    })?,
            );
        }
        if nums.len() == 3 {
            return Ok(IrValue::Vec3([nums[0], nums[1], nums[2]]));
        }
    }

    if s.starts_with("Vector2(") && s.ends_with(')') {
        let inner = &s["Vector2(".len()..s.len() - 1];
        let mut nums = Vec::new();
        for p in inner.split(',') {
            nums.push(
                p.trim()
                    .parse::<f32>()
                    .map_err(|_| GdParseError::InvalidNumber {
                        line: line_num,
                        literal: p.trim().to_string(),
                    })?,
            );
        }
        if nums.len() == 2 {
            return Ok(IrValue::Vec2([nums[0], nums[1]]));
        }
    }

    if s.starts_with("Color(") && s.ends_with(')') {
        let inner = &s["Color(".len()..s.len() - 1];
        let mut nums = Vec::new();
        for p in inner.split(',') {
            nums.push(
                p.trim()
                    .parse::<f32>()
                    .map_err(|_| GdParseError::InvalidNumber {
                        line: line_num,
                        literal: p.trim().to_string(),
                    })?,
            );
        }
        if nums.len() == 3 {
            return Ok(IrValue::Color([nums[0], nums[1], nums[2], 1.0]));
        }
        if nums.len() == 4 {
            return Ok(IrValue::Color([nums[0], nums[1], nums[2], nums[3]]));
        }
    }

    if s.starts_with('[') && s.ends_with(']') {
        let inner = s[1..s.len() - 1].trim();
        if inner.is_empty() {
            return Ok(IrValue::Array(Vec::new()));
        }
        let mut items = Vec::new();
        for p in split_simple_commas(inner) {
            let clean = p.trim();
            if !clean.is_empty() {
                items.push(parse_simple_gd_value_depth(clean, line_num, depth + 1)?);
            }
        }
        return Ok(IrValue::Array(items));
    }

    if s.starts_with('{') && s.ends_with('}') {
        let inner = s[1..s.len() - 1].trim();
        if inner.is_empty() {
            return Ok(IrValue::Map(std::collections::BTreeMap::new()));
        }
        let mut map = std::collections::BTreeMap::new();
        for p in split_simple_commas(inner) {
            let clean = p.trim();
            if let Some(col) = clean.find(':') {
                let k = clean[..col].trim().trim_matches('"').trim_matches('\'');
                let v = parse_simple_gd_value_depth(clean[col + 1..].trim(), line_num, depth + 1)?;
                map.insert(k.to_string(), v);
            }
        }
        return Ok(IrValue::Map(map));
    }

    if let Ok(i) = s.parse::<i64>() {
        return Ok(IrValue::I64(i));
    }
    if let Ok(f) = s.parse::<f64>() {
        return Ok(IrValue::F64(f));
    }

    Ok(IrValue::String(s.to_string()))
}

fn split_simple_commas(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut in_quote = false;
    let mut quote_char = '"';
    let mut start = 0usize;
    let bytes = s.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if (b == b'"' || b == b'\'') && (idx == 0 || bytes[idx - 1] != b'\\') {
            if !in_quote {
                in_quote = true;
                quote_char = b as char;
            } else if b as char == quote_char {
                in_quote = false;
            }
        } else if !in_quote {
            match b {
                b'(' | b'[' | b'{' => depth += 1,
                b')' | b']' | b'}' => depth = depth.saturating_sub(1),
                b',' if depth == 0 => {
                    out.push(&s[start..idx]);
                    start = idx + 1;
                }
                _ => {}
            }
        }
    }
    if start <= s.len() {
        out.push(&s[start..]);
    }
    out
}

fn parse_signal_declaration(sig_str: &str) -> Result<GdSignalDef, GdParseError> {
    let s = sig_str.trim();
    if let Some(open) = s.find('(') {
        let name = s[..open].trim().to_string();
        let close = s.rfind(')').unwrap_or(s.len());
        let params_str = &s[open + 1..close].trim();
        let parameters = if params_str.is_empty() {
            Vec::new()
        } else {
            params_str
                .split(',')
                .map(|p| {
                    let clean = p.trim();
                    if let Some(idx) = clean.find(':') {
                        clean[..idx].trim().to_string()
                    } else if let Some(idx) = clean.find('=') {
                        clean[..idx].trim().to_string()
                    } else {
                        clean.to_string()
                    }
                })
                .filter(|p| !p.is_empty())
                .collect()
        };
        Ok(GdSignalDef { name, parameters })
    } else {
        Ok(GdSignalDef {
            name: s.to_string(),
            parameters: Vec::new(),
        })
    }
}

fn parse_func_declaration(func_str: &str) -> Result<GdFunctionDef, GdParseError> {
    // "func _ready() -> void:"
    // "func _physics_process(delta: float):"
    // "func custom_handler(trick: String, score: int):"
    let clean = func_str.trim().trim_end_matches(':');
    let (sig_part, ret_part) = if let Some(arrow_idx) = clean.find("->") {
        (
            clean[..arrow_idx].trim(),
            Some(clean[arrow_idx + 2..].trim().to_string()),
        )
    } else {
        (clean.trim(), None)
    };

    let (name, parameters) = if let Some(open) = sig_part.find('(') {
        let name = sig_part[..open].trim().to_string();
        let close = sig_part.rfind(')').unwrap_or(sig_part.len());
        let params_str = &sig_part[open + 1..close].trim();
        let params = if params_str.is_empty() {
            Vec::new()
        } else {
            params_str
                .split(',')
                .map(|p| {
                    let part = p.trim();
                    if let Some(idx) = part.find(':') {
                        part[..idx].trim().to_string()
                    } else if let Some(idx) = part.find('=') {
                        part[..idx].trim().to_string()
                    } else {
                        part.to_string()
                    }
                })
                .filter(|p| !p.is_empty())
                .collect()
        };
        (name, params)
    } else {
        (sig_part.to_string(), Vec::new())
    };

    let is_lifecycle = matches!(
        name.as_str(),
        "_ready"
            | "_enter_tree"
            | "_exit_tree"
            | "_process"
            | "_physics_process"
            | "_input"
            | "_unhandled_input"
            | "_draw"
            | "_init"
    );

    Ok(GdFunctionDef {
        name,
        parameters,
        return_type: ret_part,
        is_lifecycle,
        is_static: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::IrNode;

    const SAMPLE_GDSCRIPT: &str = r#"
class_name SkaterController
extends CharacterBody3D

# Tunable skate feel knobs
@export_range(0.0, 30.0, 0.5) var max_speed: float = 14.5
@export_range(1.0, 15.0, 0.2)
var ollie_impulse: float = 6.8
@export var skater_name: String = "SanVanSkater"
@export var is_grounded: bool = true

signal trick_landed(trick_name: String, score: int)
signal bailed()

func _ready() -> void:
    pass

func _physics_process(delta: float) -> void:
    pass

func _on_trick_landed(trick_name: String, score: int):
    pass
"#;

    #[test]
    fn parses_gdscript_exports_knobs_and_signals() {
        let module = parse_gdscript(SAMPLE_GDSCRIPT).expect("GDScript parse succeeds");
        assert_eq!(module.class_name.as_deref(), Some("SkaterController"));
        assert_eq!(module.extends, "CharacterBody3D");

        // FeelSpec knobs generated from @export_range
        assert_eq!(module.feel_knobs.len(), 2);
        let speed_knob = &module.feel_knobs[0];
        assert_eq!(speed_knob.key, "max_speed");
        assert_eq!(speed_knob.min, 0.0);
        assert_eq!(speed_knob.max, 30.0);
        assert_eq!(speed_knob.default_value, 14.5);

        let ollie_knob = &module.feel_knobs[1];
        assert_eq!(ollie_knob.key, "ollie_impulse");
        assert_eq!(ollie_knob.min, 1.0);
        assert_eq!(ollie_knob.max, 15.0);
        assert_eq!(ollie_knob.default_value, 6.8);

        // Exports
        assert_eq!(module.exports.len(), 4);
        assert_eq!(module.exports[2].name, "skater_name");
        assert_eq!(
            module.exports[2].default_value,
            Some(IrValue::String("SanVanSkater".into()))
        );

        // Signals
        assert_eq!(module.signals.len(), 2);
        assert_eq!(module.signals[0].name, "trick_landed");
        assert_eq!(module.signals[0].parameters, vec!["trick_name", "score"]);
        assert_eq!(module.signals[1].name, "bailed");
        assert!(module.signals[1].parameters.is_empty());

        // Functions
        assert_eq!(module.functions.len(), 3);
        assert_eq!(module.functions[0].name, "_ready");
        assert!(module.functions[0].is_lifecycle);
        assert_eq!(module.functions[1].name, "_physics_process");
        assert!(module.functions[1].is_lifecycle);
        assert_eq!(module.functions[1].parameters, vec!["delta"]);
        assert_eq!(module.functions[2].name, "_on_trick_landed");
        assert!(!module.functions[2].is_lifecycle);

        // Export metadata contract
        let meta = module.export_metadata();
        assert_eq!(meta.class_name.as_deref(), Some("SkaterController"));
        assert_eq!(meta.extends, "CharacterBody3D");
        assert_eq!(meta.knobs.len(), 2);
    }

    #[test]
    fn parses_starter_template_skater_controller_gd_end_to_end() {
        let gd_src = include_str!("../../../templates/godot-migration/skater_controller.gd");
        let module = parse_gdscript(gd_src).expect("template .gd parse must succeed");
        assert_eq!(module.class_name.as_deref(), Some("SkaterController"));
        assert_eq!(module.extends, "CharacterBody3D");
        assert_eq!(module.feel_knobs.len(), 3);
        assert!(module.feel_knobs.iter().any(|k| k.key == "max_speed"));
        assert!(module.feel_knobs.iter().any(|k| k.key == "ollie_impulse"));
        assert!(
            module
                .feel_knobs
                .iter()
                .any(|k| k.key == "grind_balance_damping")
        );
        assert!(module.signals.iter().any(|s| s.name == "trick_landed"));
        assert!(module.signals.iter().any(|s| s.name == "bailed"));
    }

    #[test]
    fn parses_starter_template_player_2d_gd_end_to_end() {
        let gd_src = include_str!("../../../templates/2d-platformer/player_2d.gd");
        let module = parse_gdscript(gd_src).expect("2d platformer .gd parse must succeed");
        assert_eq!(module.class_name.as_deref(), Some("Player2DController"));
        assert_eq!(module.extends, "CharacterBody2D");
        assert_eq!(module.feel_knobs.len(), 4);
        assert!(module.feel_knobs.iter().any(|k| k.key == "speed"));
        assert!(module.feel_knobs.iter().any(|k| k.key == "jump_velocity"));
        assert!(module.feel_knobs.iter().any(|k| k.key == "gravity"));
        assert!(module.feel_knobs.iter().any(|k| k.key == "coyote_time"));
        assert!(module.signals.iter().any(|s| s.name == "jumped"));
        assert!(module.signals.iter().any(|s| s.name == "landed"));
        assert!(module.signals.iter().any(|s| s.name == "goal_reached"));
    }

    fn make_test_node(name: &str) -> IrNode {
        IrNode {
            id: foreplay_ir::NodeId::new(1, 1).unwrap(),
            name: name.into(),
            class_name: "Node".into(),
            parent: None,
            instance_scene: None,
            properties: std::collections::BTreeMap::new(),
            groups: Vec::new(),
        }
    }

    // 1. Builtin Catalog Count & Structure
    #[test]
    fn test_builtin_catalog_has_over_400_entries() {
        let cat = builtin_catalog();
        assert!(
            cat.len() >= 400,
            "Catalog must have at least 400 entries, found {}",
            cat.len()
        );
        assert!(cat.iter().any(|d| d.name == "sin" && d.receiver.is_none()));
        assert!(
            cat.iter()
                .any(|d| d.name == "to_upper" && d.receiver.as_deref() == Some("String"))
        );
        assert!(
            cat.iter()
                .any(|d| d.name == "map" && d.receiver.as_deref() == Some("Array"))
        );
        assert!(
            cat.iter()
                .any(|d| d.name == "merge" && d.receiver.as_deref() == Some("Dictionary"))
        );
        assert!(
            cat.iter()
                .any(|d| d.name == "normalized" && d.receiver.as_deref() == Some("Vector3"))
        );
        assert!(
            cat.iter()
                .any(|d| d.name == "create_timer" && d.receiver.as_deref() == Some("Node"))
        );
    }

    // 2. Global Math Builtins Execution
    #[test]
    fn test_global_math_builtins_eval() {
        let src = r#"
var res_sin = 0.0
var res_clamp = 0.0
var res_lerp = 0.0
var res_remap = 0.0
var res_smooth = 0.0
var res_move = 0.0

func _ready():
    res_sin = sin(0.0)
    res_clamp = clamp(15.0, 0.0, 10.0)
    res_lerp = lerp(10.0, 20.0, 0.5)
    res_remap = remap(5.0, 0.0, 10.0, 0.0, 100.0)
    res_smooth = smoothstep(0.0, 1.0, 0.5)
    res_move = move_toward(5.0, 10.0, 2.0)
"#;
        let mut vm = GdVm::from_source(src).expect("compile");
        let mut node = make_test_node("MathTest");
        let res = vm.ready(&mut node).expect("ready");
        assert!(res.steps_executed > 0);
        assert_eq!(vm.member_vars.get("res_sin"), Some(&IrValue::F64(0.0)));
        assert_eq!(vm.member_vars.get("res_clamp"), Some(&IrValue::F64(10.0)));
        assert_eq!(vm.member_vars.get("res_lerp"), Some(&IrValue::F64(15.0)));
        assert_eq!(vm.member_vars.get("res_remap"), Some(&IrValue::F64(50.0)));
        assert_eq!(vm.member_vars.get("res_smooth"), Some(&IrValue::F64(0.5)));
        assert_eq!(vm.member_vars.get("res_move"), Some(&IrValue::F64(7.0)));
    }

    // 3. Global Utility Builtins Execution
    #[test]
    fn test_global_utility_builtins() {
        let src = r#"
var type_code = 0
var type_name = ""
var stringified = ""
var cast_int = 0
var cast_float = 0.0
var arr_len = 0
var int_range = []

func _ready():
    type_code = typeof("hello")
    type_name = type_string(type_code)
    stringified = str(42)
    cast_int = int("123")
    cast_float = float("3.25")
    arr_len = len([1, 2, 3])
    int_range = range(0, 5)
"#;
        let mut vm = GdVm::from_source(src).expect("compile");
        let mut node = make_test_node("UtilTest");
        vm.ready(&mut node).expect("ready");
        assert_eq!(vm.member_vars.get("type_code"), Some(&IrValue::I64(4))); // TYPE_STRING = 4
        assert_eq!(
            vm.member_vars.get("type_name"),
            Some(&IrValue::String("String".into()))
        );
        assert_eq!(
            vm.member_vars.get("stringified"),
            Some(&IrValue::String("42".into()))
        );
        assert_eq!(vm.member_vars.get("cast_int"), Some(&IrValue::I64(123)));
        assert_eq!(vm.member_vars.get("cast_float"), Some(&IrValue::F64(3.25)));
        assert_eq!(vm.member_vars.get("arr_len"), Some(&IrValue::I64(3)));
        assert_eq!(
            vm.member_vars.get("int_range"),
            Some(&IrValue::Array(vec![
                IrValue::I64(0),
                IrValue::I64(1),
                IrValue::I64(2),
                IrValue::I64(3),
                IrValue::I64(4)
            ]))
        );
    }

    // 4. String Methods Execution
    #[test]
    fn test_string_methods_suite() {
        let src = r#"
var upper = ""
var snake = ""
var sub = ""
var joined = ""
var path = ""
var is_beg = false

func _ready():
    var txt = "godot_engine"
    upper = txt.to_upper()
    snake = "PlayerController".to_snake_case()
    sub = txt.substr(0, 5)
    joined = ",".join(["a", "b", "c"])
    path = "res://scenes".path_join("player.tscn")
    is_beg = txt.begins_with("godot")
"#;
        let mut vm = GdVm::from_source(src).expect("compile");
        let mut node = make_test_node("StrTest");
        vm.ready(&mut node).expect("ready");
        assert_eq!(
            vm.member_vars.get("upper"),
            Some(&IrValue::String("GODOT_ENGINE".into()))
        );
        assert_eq!(
            vm.member_vars.get("snake"),
            Some(&IrValue::String("player_controller".into()))
        );
        assert_eq!(
            vm.member_vars.get("sub"),
            Some(&IrValue::String("godot".into()))
        );
        assert_eq!(
            vm.member_vars.get("joined"),
            Some(&IrValue::String("a,b,c".into()))
        );
        assert_eq!(
            vm.member_vars.get("path"),
            Some(&IrValue::String("res://scenes/player.tscn".into()))
        );
        assert_eq!(vm.member_vars.get("is_beg"), Some(&IrValue::Bool(true)));
    }

    // 5. Array Methods (Mutation, Slicing, Sorting)
    #[test]
    fn test_array_methods_basic() {
        let src = r#"
var list = [3, 1, 4]
var popped = 0
var has_item = false

func _ready():
    list.push_back(2)
    list.sort()
    popped = list.pop_back()
    has_item = list.has(3)
"#;
        let mut vm = GdVm::from_source(src).expect("compile");
        let mut node = make_test_node("ArrTest");
        vm.ready(&mut node).expect("ready");
        assert_eq!(vm.member_vars.get("popped"), Some(&IrValue::I64(4)));
        assert_eq!(vm.member_vars.get("has_item"), Some(&IrValue::Bool(true)));
        assert_eq!(
            vm.member_vars.get("list"),
            Some(&IrValue::Array(vec![
                IrValue::I64(1),
                IrValue::I64(2),
                IrValue::I64(3),
            ]))
        );
    }

    // 6. Higher-Order Array Methods with Lambdas: map, filter, reduce, any, all
    #[test]
    fn test_array_map_filter_reduce_lambdas() {
        let src = r#"
var doubled = []
var evens = []
var sum = 0
var has_large = false
var all_positive = false

func _ready():
    var nums = [1, 2, 3, 4]
    doubled = nums.map(func(x): return x * 2)
    evens = nums.filter(func(x): return x % 2 == 0)
    sum = nums.reduce(func(acc, x): return acc + x, 0)
    has_large = nums.any(func(x): return x > 3)
    all_positive = nums.all(func(x): return x > 0)
"#;
        let mut vm = GdVm::from_source(src).expect("compile");
        let mut node = make_test_node("HigherOrderTest");
        vm.ready(&mut node).expect("ready");

        assert_eq!(
            vm.member_vars.get("doubled"),
            Some(&IrValue::Array(vec![
                IrValue::I64(2),
                IrValue::I64(4),
                IrValue::I64(6),
                IrValue::I64(8),
            ]))
        );
        assert_eq!(
            vm.member_vars.get("evens"),
            Some(&IrValue::Array(vec![IrValue::I64(2), IrValue::I64(4),]))
        );
        assert_eq!(vm.member_vars.get("sum"), Some(&IrValue::I64(10)));
        assert_eq!(vm.member_vars.get("has_large"), Some(&IrValue::Bool(true)));
        assert_eq!(
            vm.member_vars.get("all_positive"),
            Some(&IrValue::Bool(true))
        );
    }

    // 7. Dictionary Methods
    #[test]
    fn test_dictionary_methods_suite() {
        let src = r#"
var dict = {"hp": 100, "mana": 50}
var has_hp = false
var erased = false
var hp_val = 0

func _ready():
    has_hp = dict.has("hp")
    hp_val = dict.get("hp", 0)
    erased = dict.erase("mana")
"#;
        let mut vm = GdVm::from_source(src).expect("compile");
        let mut node = make_test_node("DictTest");
        vm.ready(&mut node).expect("ready");
        assert_eq!(vm.member_vars.get("has_hp"), Some(&IrValue::Bool(true)));
        assert_eq!(vm.member_vars.get("hp_val"), Some(&IrValue::I64(100)));
        assert_eq!(vm.member_vars.get("erased"), Some(&IrValue::Bool(true)));
    }

    // 8. Vector2 Builtin Operations
    #[test]
    fn test_vector2_methods_suite() {
        let src = r#"
var len = 0.0
var normalized_v = Vector2(0.0, 0.0)
var dist = 0.0
var dot_prod = 0.0

func _ready():
    var v1 = Vector2(3.0, 4.0)
    var v2 = Vector2(3.0, 0.0)
    len = v1.length()
    normalized_v = v1.normalized()
    dist = v1.distance_to(v2)
    dot_prod = v1.dot(v2)
"#;
        let mut vm = GdVm::from_source(src).expect("compile");
        let mut node = make_test_node("Vec2Test");
        vm.ready(&mut node).expect("ready");
        assert_eq!(vm.member_vars.get("len"), Some(&IrValue::F64(5.0)));
        assert_eq!(
            vm.member_vars.get("normalized_v"),
            Some(&IrValue::Vec2([0.6, 0.8]))
        );
        assert_eq!(vm.member_vars.get("dist"), Some(&IrValue::F64(4.0)));
        assert_eq!(vm.member_vars.get("dot_prod"), Some(&IrValue::F64(9.0)));
    }

    // 9. Vector3 Builtin Operations
    #[test]
    fn test_vector3_methods_suite() {
        let src = r#"
var len = 0.0
var cross_res = Vector3(0.0, 0.0, 0.0)

func _ready():
    var a = Vector3(1.0, 0.0, 0.0)
    var b = Vector3(0.0, 1.0, 0.0)
    len = a.length()
    cross_res = a.cross(b)
"#;
        let mut vm = GdVm::from_source(src).expect("compile");
        let mut node = make_test_node("Vec3Test");
        vm.ready(&mut node).expect("ready");
        assert_eq!(vm.member_vars.get("len"), Some(&IrValue::F64(1.0)));
        assert_eq!(
            vm.member_vars.get("cross_res"),
            Some(&IrValue::Vec3([0.0, 0.0, 1.0]))
        );
    }

    // 10. Color Methods
    #[test]
    fn test_color_methods_suite() {
        let src = r#"
var html = ""
var inv = Color(0.0, 0.0, 0.0, 0.0)

func _ready():
    var c = Color(1.0, 0.0, 0.0, 1.0)
    html = c.to_html()
    inv = c.inverted()
"#;
        let mut vm = GdVm::from_source(src).expect("compile");
        let mut node = make_test_node("ColorTest");
        vm.ready(&mut node).expect("ready");
        assert_eq!(
            vm.member_vars.get("html"),
            Some(&IrValue::String("ff0000ff".into()))
        );
        assert_eq!(
            vm.member_vars.get("inv"),
            Some(&IrValue::Color([0.0, 1.0, 1.0, 1.0]))
        );
    }

    // 11. First-Class Callable: Callable(self, name), bind(), call(), callv()
    #[test]
    fn test_callable_first_class_and_binding() {
        let src = r#"
var res_call = 0
var res_callv = 0
var is_valid_c = false

func multiply(a, b):
    return a * b

func _ready():
    var c = Callable(self, "multiply")
    is_valid_c = c.is_valid()
    var bound_mul = c.bind(3)
    res_call = bound_mul.call(10)
    res_callv = c.callv([7, 6])
"#;
        let mut vm = GdVm::from_source(src).expect("compile");
        let mut node = make_test_node("CallableTest");
        vm.ready(&mut node).expect("ready");
        assert_eq!(vm.member_vars.get("is_valid_c"), Some(&IrValue::Bool(true)));
        assert_eq!(vm.member_vars.get("res_call"), Some(&IrValue::I64(30)));
        assert_eq!(vm.member_vars.get("res_callv"), Some(&IrValue::I64(42)));
    }

    // 12. Inline Lambda Expressions
    #[test]
    fn test_inline_lambda_expression() {
        let src = r#"
var outcome = 0

func _ready():
    var add = func(x, y = 5): return x + y
    outcome = add.call(10)
"#;
        let mut vm = GdVm::from_source(src).expect("compile");
        let mut node = make_test_node("LambdaTest");
        vm.ready(&mut node).expect("ready");
        assert_eq!(vm.member_vars.get("outcome"), Some(&IrValue::I64(15)));
    }

    // 13. `super` Method Call Dispatch
    #[test]
    fn test_super_method_call_dispatch() {
        let base_src = r#"
var base_val = 100

func calculate_bonus(amount):
    base_val += amount
    return base_val
"#;
        let derived_src = r#"
extends BaseClass
var final_score = 0

func _ready():
    final_score = super.calculate_bonus(50) + 5
"#;
        let base_vm = GdVm::from_source(base_src).expect("compile base");
        let mut derived_vm = GdVm::from_source(derived_src).expect("compile derived");
        derived_vm.register_base_class("BaseClass", base_vm);

        let mut node = make_test_node("SuperTest");
        derived_vm.ready(&mut node).expect("ready");
        assert_eq!(
            derived_vm.member_vars.get("final_score"),
            Some(&IrValue::I64(155))
        );
    }

    // 14. `super` Direct Invocation
    #[test]
    fn test_super_direct_invocation() {
        let base_src = r#"
var initialized = false

func _ready():
    initialized = true
"#;
        let derived_src = r#"
extends BaseClass
var ready_called = false

func _ready():
    super()
    ready_called = true
"#;
        let base_vm = GdVm::from_source(base_src).expect("compile base");
        let mut derived_vm = GdVm::from_source(derived_src).expect("compile derived");
        derived_vm.register_base_class("BaseClass", base_vm);

        let mut node = make_test_node("SuperDirectTest");
        derived_vm.ready(&mut node).expect("ready");
        assert_eq!(
            derived_vm.member_vars.get("ready_called"),
            Some(&IrValue::Bool(true))
        );
        assert_eq!(
            derived_vm.member_vars.get("initialized"),
            Some(&IrValue::Bool(true))
        );
    }

    // 15. Godot 4 `match` Statements: Literals & Wildcard
    #[test]
    fn test_match_statement_literals_and_wildcard() {
        let src = r#"
var result1 = ""
var result2 = ""

func eval_code(code):
    match code:
        1:
            return "one"
        2:
            return "two"
        _:
            return "unknown"

func _ready():
    result1 = eval_code(1)
    result2 = eval_code(99)
"#;
        let mut vm = GdVm::from_source(src).expect("compile");
        let mut node = make_test_node("MatchLitTest");
        vm.ready(&mut node).expect("ready");
        assert_eq!(
            vm.member_vars.get("result1"),
            Some(&IrValue::String("one".into()))
        );
        assert_eq!(
            vm.member_vars.get("result2"),
            Some(&IrValue::String("unknown".into()))
        );
    }

    // 16. Godot 4 `match` Statements: Multiple Comma-Separated Patterns
    #[test]
    fn test_match_multiple_comma_separated_patterns() {
        let src = r#"
var matched_group = ""

func categorize(code):
    match code:
        1, 2, 3:
            return "low"
        4, 5, 6:
            return "mid"
        _:
            return "high"

func _ready():
    matched_group = categorize(2)
"#;
        let mut vm = GdVm::from_source(src).expect("compile");
        let mut node = make_test_node("MatchCommaTest");
        vm.ready(&mut node).expect("ready");
        assert_eq!(
            vm.member_vars.get("matched_group"),
            Some(&IrValue::String("low".into()))
        );
    }

    // 17. Godot 4 `match` Statements: Variable Binding & `when` Guards
    #[test]
    fn test_match_variable_binding_with_when_guard() {
        let src = r#"
var category = ""

func check_val(x):
    match x:
        var n when n > 50:
            return "huge"
        var n when n > 10:
            return "medium"
        _:
            return "small"

func _ready():
    category = check_val(25)
"#;
        let mut vm = GdVm::from_source(src).expect("compile");
        let mut node = make_test_node("MatchGuardTest");
        vm.ready(&mut node).expect("ready");
        assert_eq!(
            vm.member_vars.get("category"),
            Some(&IrValue::String("medium".into()))
        );
    }

    // 18. Godot 4 `match` Statements: Array Destructuring with `..` Rest
    #[test]
    fn test_match_array_destructuring_with_rest() {
        let src = r#"
var head_item = 0

func _ready():
    var items = [100, 200, 300]
    match items:
        [var head, ..]:
            head_item = head
        _:
            head_item = -1
"#;
        let mut vm = GdVm::from_source(src).expect("compile");
        let mut node = make_test_node("MatchArrayTest");
        vm.ready(&mut node).expect("ready");
        assert_eq!(vm.member_vars.get("head_item"), Some(&IrValue::I64(100)));
    }

    // 19. Godot 4 `match` Statements: Dictionary Destructuring with Guards
    #[test]
    fn test_match_dictionary_destructuring_with_guard() {
        let src = r#"
var hit_dmg = 0

func _ready():
    var event = {"type": "hit", "dmg": 75}
    match event:
        {"type": "hit", "dmg": var d} when d >= 50:
            hit_dmg = d
        _:
            hit_dmg = 0
"#;
        let mut vm = GdVm::from_source(src).expect("compile");
        let mut node = make_test_node("MatchDictTest");
        vm.ready(&mut node).expect("ready");
        assert_eq!(vm.member_vars.get("hit_dmg"), Some(&IrValue::I64(75)));
    }

    // 20. Typed Collections: Array[int] and Coercion
    #[test]
    fn test_typed_array_coercion() {
        let src = r#"
@export var numbers: Array[int] = [1.8, 2.3]

func _ready():
    pass
"#;
        let mut vm = GdVm::from_source(src).expect("compile");
        let mut node = make_test_node("TypedArrayTest");
        vm.ready(&mut node).expect("ready");
        assert_eq!(
            vm.member_vars.get("numbers"),
            Some(&IrValue::Array(vec![IrValue::I64(1), IrValue::I64(2),]))
        );
    }

    // 21. Typed Collections: Dictionary[String, int]
    #[test]
    fn test_typed_dictionary_coercion() {
        let src = r#"
var stats: Dictionary[String, int] = {"level": 5.0}

func _ready():
    pass
"#;
        let mut vm = GdVm::from_source(src).expect("compile");
        let mut node = make_test_node("TypedDictTest");
        vm.ready(&mut node).expect("ready");
        assert_eq!(
            vm.member_vars.get("stats"),
            Some(&IrValue::Map({
                let mut m = std::collections::BTreeMap::new();
                m.insert("level".into(), IrValue::I64(5));
                m
            }))
        );
    }

    // 22. Suspendable Coroutines: Timer Await & tick_timers
    #[test]
    fn test_await_timer_coroutine_tick_and_resumption() {
        let src = r#"
var stage = 0

func _ready():
    stage = 1
    await create_timer(0.5).timeout
    stage = 2
"#;
        let mut vm = GdVm::from_source(src).expect("compile");
        let mut node = make_test_node("TimerCoroTest");

        // 1. Initial call suspends
        let outcome = vm.call_or_suspend("_ready", &[], &mut node).expect("call");
        match outcome {
            GdCoroutineOutcome::Suspended {
                coroutine_id,
                target,
            } => {
                assert_eq!(coroutine_id, 1);
                assert!(
                    matches!(target, AwaitTarget::Timer { remaining_sec } if remaining_sec == 0.5)
                );
            }
            _ => panic!("Expected coroutine suspension on timer"),
        }
        assert_eq!(vm.member_vars.get("stage"), Some(&IrValue::I64(1)));

        // 2. Tick 0.2s -> Still suspended
        let resumed_mid = vm.tick_timers(0.2).expect("tick");
        assert!(resumed_mid.is_empty());
        assert_eq!(vm.member_vars.get("stage"), Some(&IrValue::I64(1)));

        // 3. Tick 0.4s -> Expires and completes!
        let resumed_final = vm.tick_timers(0.4).expect("tick");
        assert_eq!(resumed_final.len(), 1);
        assert_eq!(vm.member_vars.get("stage"), Some(&IrValue::I64(2)));
    }

    // 23. Suspendable Coroutines: Signal Await & emit_signal_resume
    #[test]
    fn test_await_signal_coroutine_resumption() {
        let src = r#"
var finished = false

func _ready():
    await self.level_cleared
    finished = true
"#;
        let mut vm = GdVm::from_source(src).expect("compile");
        let mut node = make_test_node("SignalCoroTest");

        let outcome = vm.call_or_suspend("_ready", &[], &mut node).expect("call");
        assert!(matches!(outcome, GdCoroutineOutcome::Suspended { .. }));
        assert_eq!(vm.member_vars.get("finished"), Some(&IrValue::Bool(false)));

        // Resume by emitting signal
        let res = vm.emit_signal_resume("level_cleared", &[]).expect("resume");
        assert_eq!(res.len(), 1);
        assert_eq!(vm.member_vars.get("finished"), Some(&IrValue::Bool(true)));
    }

    // 24. LSP: Document Analysis (Symbols, Diagnostics, Executable Lines)
    #[test]
    fn test_lsp_document_analysis_symbols_and_lines() {
        let src = r#"
class_name TestHero
extends CharacterBody3D

signal hero_spawned(pos: Vector3)

@export var max_health: int = 100
var current_health: int = 100

func _ready() -> void:
    current_health = max_health
    pass
"#;
        let analyzer = GdLspAnalyzer::new();
        let doc = analyzer.analyze_document("file:///hero.gd", src);

        assert_eq!(doc.uri, "file:///hero.gd");
        assert!(
            doc.symbols
                .iter()
                .any(|s| s.name == "TestHero" && s.kind == GdSymbolKind::Class)
        );
        assert!(
            doc.symbols
                .iter()
                .any(|s| s.name == "hero_spawned" && s.kind == GdSymbolKind::Signal)
        );
        assert!(
            doc.symbols
                .iter()
                .any(|s| s.name == "max_health" && s.kind == GdSymbolKind::Property)
        );
        assert!(
            doc.symbols
                .iter()
                .any(|s| s.name == "_ready" && s.kind == GdSymbolKind::Function)
        );
        assert!(doc.executable_lines.contains(&11)); // current_health = max_health
        assert!(!doc.executable_lines.contains(&12)); // pass is excluded
    }

    // 25. LSP: Auto-Completion (Context-Aware: Dot, Annotation, Keywords)
    #[test]
    fn test_lsp_completions_dot_and_annotations() {
        let analyzer = GdLspAnalyzer::new();
        let src = "func _ready():\n    my_str.\n";

        // After dot -> Method completions
        let completions_dot = analyzer.complete_at(src, 2, 11);
        assert!(completions_dot.iter().any(|c| c.label == "to_upper"));
        assert!(completions_dot.iter().any(|c| c.label == "length"));

        // After @ -> Annotations
        let src_anno = "@\n";
        let completions_anno = analyzer.complete_at(src_anno, 1, 1);
        assert!(completions_anno.iter().any(|c| c.label == "@export"));
        assert!(completions_anno.iter().any(|c| c.label == "@onready"));

        // General completions
        let src_gen = "va\n";
        let completions_gen = analyzer.complete_at(src_gen, 1, 2);
        assert!(completions_gen.iter().any(|c| c.label == "var"));
        assert!(completions_gen.iter().any(|c| c.label == "sin"));
    }

    // 26. LSP: Hover and Definition Lookup
    #[test]
    fn test_lsp_hover_and_definition_lookup() {
        let analyzer = GdLspAnalyzer::new();
        let src = "class_name Player\nfunc _ready():\n    var x = sin(0.5)\n";

        // Hover over `sin`
        let hover = analyzer.hover_at(src, 3, 14).expect("hover info found");
        assert!(hover.contents.contains("sin(angle_rad: float) -> float"));

        // Goto definition of `Player`
        let loc = analyzer
            .goto_definition(src, 1, 13)
            .expect("definition found");
        assert_eq!(loc.range.start.line, 1);
    }

    // 27. Annotations (@icon, @onready, @export_enum, @export_flags, @export_file, @export_dir)
    #[test]
    fn test_godot4_annotations_and_onready_lifecycle() {
        let src = r#"
@icon("res://icons/hero.svg")
class_name HeroUnit
extends CharacterBody3D

@export_enum("Idle", "Run:2", "Jump:4") var state: int = 0
@export_flags("Fire", "Water:2", "Earth:4") var resistances: int = 3
@export_file("*.tscn", "*.tres") var spawn_scene: String = "res://enemy.tscn"
@export_dir var save_folder: String = "user://saves"
@onready var weapon = $Rig/Weapon
@onready
var hud_label = get_node("UI/HudLabel")

var ready_weapon_name = ""

func _ready():
    ready_weapon_name = weapon.name
"#;
        let module = parse_gdscript(src).expect("annotations parse");
        assert_eq!(module.icon_path.as_deref(), Some("res://icons/hero.svg"));
        assert_eq!(module.exports.len(), 4);
        assert_eq!(
            module.exports[0].export_hint,
            Some(GdExportHint::Enum(vec![
                ("Idle".into(), None),
                ("Run".into(), Some(2)),
                ("Jump".into(), Some(4)),
            ]))
        );
        assert_eq!(
            module.exports[1].export_hint,
            Some(GdExportHint::Flags(vec![
                ("Fire".into(), None),
                ("Water".into(), Some(2)),
                ("Earth".into(), Some(4)),
            ]))
        );
        assert_eq!(
            module.exports[2].export_hint,
            Some(GdExportHint::File {
                filters: vec!["*.tscn".into(), "*.tres".into()]
            })
        );
        assert_eq!(module.exports[3].export_hint, Some(GdExportHint::Dir));
        assert_eq!(module.onready_vars.len(), 2);

        let mut vm = GdVm::from_source(src).expect("vm compile");
        // @onready vars are Nil BEFORE `_ready()` runs!
        assert!(!vm.onready_initialized);
        assert_eq!(vm.member_vars.get("weapon"), Some(&IrValue::Nil));
        assert_eq!(vm.member_vars.get("hud_label"), Some(&IrValue::Nil));

        let mut node = make_test_node("HeroUnit");
        vm.ready(&mut node).expect("ready runs @onready");
        assert!(vm.onready_initialized);
        assert_eq!(
            vm.member_vars.get("ready_weapon_name"),
            Some(&IrValue::String("Weapon".into()))
        );
    }

    // 28. `const` type inference, `:=` inference, immutability, and `static func`
    #[test]
    fn test_const_type_inference_and_static_func() {
        let util_src = r#"
class_name MathHelper
const GRAVITY = 9.8
const SCALE := 2.0
const DOUBLE_G = GRAVITY * SCALE
const TAGS = ["fast", "solid"]

static func compute_impulse(mass: float) -> float:
    return mass * DOUBLE_G

static func bad_self_access():
    return self
"#;
        let mut util_vm = GdVm::from_source(util_src).expect("compile util");
        assert_eq!(util_vm.var_types.get("GRAVITY"), Some(&GdType::Float));
        assert_eq!(util_vm.var_types.get("SCALE"), Some(&GdType::Float));
        assert_eq!(util_vm.var_types.get("DOUBLE_G"), Some(&GdType::Float));
        assert_eq!(
            util_vm.var_types.get("TAGS"),
            Some(&GdType::Array(Box::new(GdType::String)))
        );
        assert_eq!(util_vm.constants.get("DOUBLE_G"), Some(&IrValue::F64(19.6)));

        // Direct static call without IrNode
        let res = util_vm
            .call_static_method("compute_impulse", &[IrValue::F64(3.0)])
            .expect("static call");
        assert!(
            (match res.return_value {
                Some(IrValue::F64(v)) => v,
                _ => panic!("expected f64"),
            } - 58.8)
                .abs()
                < 1e-6
        );

        // Accessing `self` inside static func must fail with TypeError
        let err = util_vm
            .call_static_method("bad_self_access", &[])
            .unwrap_err();
        assert!(matches!(err, VmError::TypeError { .. }));

        // Cross-class static call + const immutability check
        let caller_src = r#"
const MAX_SPEED = 20
var impulse = 0.0

func _ready():
    impulse = MathHelper.compute_impulse(2.0)

func try_mutate_const():
    MAX_SPEED = 99
"#;
        let mut caller_vm = GdVm::from_source(caller_src).expect("compile caller");
        caller_vm.register_base_class("MathHelper", util_vm);
        let mut node = make_test_node("Caller");
        caller_vm.ready(&mut node).expect("ready");
        assert!(
            (match caller_vm.member_vars.get("impulse") {
                Some(IrValue::F64(v)) => *v,
                _ => panic!("expected f64"),
            } - 39.2)
                .abs()
                < 1e-6
        );

        let mut_err = caller_vm
            .call_method("try_mutate_const", &[], &mut node)
            .unwrap_err();
        assert!(matches!(mut_err, VmError::TypeError { .. }));
    }

    // 29. Strict runtime enforcement on `Array[T]` and `Dictionary[K, V]` mutations
    #[test]
    fn test_typed_collections_runtime_enforcement() {
        let src = r#"
var scores: Array[int] = [10, 20]
var lookup: Dictionary[int, String] = {}

func good_ops():
    scores.append(30)
    scores[0] = 15
    lookup[42] = "answer"
    var local_nums: Array[int] = [1, 2]
    local_nums.push_back(3)
    return local_nums.size()

func bad_array_append():
    scores.append("not_a_number")

func bad_array_subscript():
    scores[1] = "invalid"

func bad_dict_key():
    lookup["not_an_int"] = "oops"

func bad_local_array():
    var local_nums: Array[int] = [1, 2]
    local_nums.append("boom")
"#;
        let mut vm = GdVm::from_source(src).expect("compile");
        let mut node = make_test_node("TypedColTest");

        let ok_res = vm
            .call_method("good_ops", &[], &mut node)
            .expect("good_ops");
        assert_eq!(ok_res.return_value, Some(IrValue::I64(3)));
        assert_eq!(
            vm.member_vars.get("scores"),
            Some(&IrValue::Array(vec![
                IrValue::I64(15),
                IrValue::I64(20),
                IrValue::I64(30),
            ]))
        );

        assert!(matches!(
            vm.call_method("bad_array_append", &[], &mut node),
            Err(VmError::TypeError { .. })
        ));
        assert!(matches!(
            vm.call_method("bad_array_subscript", &[], &mut node),
            Err(VmError::TypeError { .. })
        ));
        assert!(matches!(
            vm.call_method("bad_dict_key", &[], &mut node),
            Err(VmError::TypeError { .. })
        ));
        assert!(matches!(
            vm.call_method("bad_local_array", &[], &mut node),
            Err(VmError::TypeError { .. })
        ));
    }

    // 30. Advanced `match` patterns: array prefix/suffix/rest binding, dict existence/open, consts, unary guards
    #[test]
    fn test_match_advanced_patterns_and_guards() {
        let src = r#"
const CRIT_CODE = 99
var out_first = 0
var out_last = 0
var out_mid_len = 0
var out_dict_hit = false
var out_const_hit = ""

func classify_arr(arr):
    match arr:
        [var first, ..var middle, var last] when first < last:
            out_first = first
            out_last = last
            out_mid_len = middle.size()
            return "ordered"
        [.., var tail]:
            return tail
        _:
            return "other"

func classify_event(ev, blocked):
    match ev:
        {"kind": "crit", "bonus"} when not blocked:
            out_dict_hit = true
            return "crit_bonus"
        _:
            return "normal"

func classify_code(c):
    match c:
        CRIT_CODE:
            out_const_hit = "matched_const"
        _:
            out_const_hit = "miss"
"#;
        let mut vm = GdVm::from_source(src).expect("compile");
        let mut node = make_test_node("MatchAdvTest");

        let r1 = vm
            .call_method(
                "classify_arr",
                &[IrValue::Array(vec![
                    IrValue::I64(1),
                    IrValue::I64(2),
                    IrValue::I64(3),
                    IrValue::I64(9),
                ])],
                &mut node,
            )
            .expect("classify_arr");
        assert_eq!(r1.return_value, Some(IrValue::String("ordered".into())));
        assert_eq!(vm.member_vars.get("out_first"), Some(&IrValue::I64(1)));
        assert_eq!(vm.member_vars.get("out_last"), Some(&IrValue::I64(9)));
        assert_eq!(vm.member_vars.get("out_mid_len"), Some(&IrValue::I64(2)));

        let mut ev = std::collections::BTreeMap::new();
        ev.insert("kind".into(), IrValue::String("crit".into()));
        ev.insert("bonus".into(), IrValue::I64(10));
        ev.insert("extra".into(), IrValue::Bool(true));
        let r2 = vm
            .call_method(
                "classify_event",
                &[IrValue::Map(ev), IrValue::Bool(false)],
                &mut node,
            )
            .expect("classify_event");
        assert_eq!(r2.return_value, Some(IrValue::String("crit_bonus".into())));
        assert_eq!(
            vm.member_vars.get("out_dict_hit"),
            Some(&IrValue::Bool(true))
        );

        vm.call_method("classify_code", &[IrValue::I64(99)], &mut node)
            .expect("classify_code");
        assert_eq!(
            vm.member_vars.get("out_const_hit"),
            Some(&IrValue::String("matched_const".into()))
        );
    }

    // 31. Multi-emitter `await emitter.signal_name`, signal connections, and `preload()`/`load()` hooks
    #[test]
    fn test_multi_emitter_signals_and_resource_resolver_hooks() {
        let resolver = std::sync::Arc::new(
            MapResourceResolver::new()
                .with_scene("res://scenes/bullet.tscn", "PlasmaBullet")
                .with_resource(
                    "res://data/config.tres",
                    IrValue::String("difficulty=hard".into()),
                ),
        );

        let src = r#"
const BULLET_SCENE = preload("res://scenes/bullet.tscn")
@onready var boss = $Boss
@onready var minion = $Minion
var loaded_cfg = ""
var spawned_name = ""
var boss_reward = 0
var callback_hits = 0

func on_boss_hit(dmg):
    callback_hits += dmg

func _ready():
    boss.hit.connect(Callable(self, "on_boss_hit"))
    loaded_cfg = load("res://data/config.tres")
    var inst = BULLET_SCENE.instantiate()
    spawned_name = inst.name

func wait_for_boss():
    var reward = await boss.defeated
    boss_reward = reward
"#;
        let mut vm = GdVm::from_source_with_resolver(src, resolver).expect("compile with resolver");
        // Compile-time preload cache already populated!
        assert!(
            vm.preloaded_resources
                .contains_key("res://scenes/bullet.tscn")
        );

        let mut node = make_test_node("Arena");
        vm.ready(&mut node).expect("ready");
        assert_eq!(
            vm.member_vars.get("loaded_cfg"),
            Some(&IrValue::String("difficulty=hard".into()))
        );
        assert_eq!(
            vm.member_vars.get("spawned_name"),
            Some(&IrValue::String("PlasmaBullet".into()))
        );

        // Connected signal listener routes ONLY from `Boss`
        vm.emit_signal_from("Minion", "hit", &[IrValue::I64(10)])
            .expect("minion hit ignored");
        assert_eq!(vm.member_vars.get("callback_hits"), Some(&IrValue::I64(0)));
        vm.emit_signal_from("Boss", "hit", &[IrValue::I64(25)])
            .expect("boss hit delivered");
        assert_eq!(vm.member_vars.get("callback_hits"), Some(&IrValue::I64(25)));

        // Multi-emitter await routing + payload capture
        let out = vm
            .call_or_suspend("wait_for_boss", &[], &mut node)
            .expect("suspend on boss.defeated");
        match out {
            GdCoroutineOutcome::Suspended { target, .. } => {
                assert_eq!(
                    target,
                    AwaitTarget::Signal {
                        emitter: Some("Boss".into()),
                        signal_name: "defeated".into(),
                    }
                );
            }
            _ => panic!("expected suspension"),
        }

        // Wrong emitter must NOT resume coroutine
        let wrong = vm
            .emit_signal_from("Minion", "defeated", &[IrValue::I64(5)])
            .expect("wrong emitter");
        assert!(wrong.is_empty());
        assert_eq!(vm.member_vars.get("boss_reward"), Some(&IrValue::I64(0)));

        // Right emitter resumes and binds payload into `reward` -> `boss_reward`
        let right = vm
            .emit_signal_from("Boss", "defeated", &[IrValue::I64(500)])
            .expect("right emitter");
        assert_eq!(right.len(), 1);
        assert_eq!(vm.member_vars.get("boss_reward"), Some(&IrValue::I64(500)));
    }

    // 32. LSP Parity: semantic tokens, scope-aware go-to-definition, find-references, and signature help
    #[test]
    fn test_lsp_semantic_tokens_goto_def_find_refs_and_signature_help() {
        let src = r#"@icon("res://hero.svg")
class_name ArenaHero
extends CharacterBody3D

signal damaged(amount: int, source: String)
const BASE_HP: int = 100
@export_enum("Light", "Heavy") var weight_class: int = 0

static func compute_damage(base: float, mult: float = 1.5) -> float:
    var scaled = base * mult
    return scaled

func apply_hit(amount: int) -> void:
    var label: String = "hit"
    var upper = label.substr(0, 2)
    var dmg = compute_damage(float(amount), 2.0)
    var clamped = clamp(dmg, 0.0, float(BASE_HP))
    # BASE_HP inside comment should not be a reference
    damaged.emit(int(clamped), upper)

func other_fn(amount: int) -> int:
    return amount + BASE_HP
"#;
        let analyzer = GdLspAnalyzer::new();

        // 1. Semantic tokens + LSP delta encoding
        let tokens = analyzer.semantic_tokens(src);
        assert!(
            tokens
                .iter()
                .any(|t| t.token_type == GdSemanticTokenType::Annotation)
        );
        assert!(
            tokens
                .iter()
                .any(|t| t.token_type == GdSemanticTokenType::Class)
        );
        assert!(tokens.iter().any(|t| {
            t.token_type == GdSemanticTokenType::Function
                && (t.modifiers & GdSemanticTokenModifier::Static.bit()) != 0
        }));
        assert!(tokens.iter().any(|t| {
            t.token_type == GdSemanticTokenType::Constant
                && (t.modifiers & GdSemanticTokenModifier::Readonly.bit()) != 0
        }));
        assert!(
            tokens
                .iter()
                .any(|t| t.token_type == GdSemanticTokenType::Comment)
        );
        let delta = encode_semantic_tokens_delta(&tokens);
        assert_eq!(delta.len(), tokens.len() * 5);

        // 2. Scope-aware go-to-definition (`SymbolRef` -> exact declaration range)
        // Line 16: `compute_damage(float(amount), 2.0)` -> `amount` resolves to line 13 param, NOT line 21!
        let line16 = src.lines().nth(15).unwrap();
        let amount_col = line16.find("amount").unwrap() + 1;
        let (sym_ref, decl_range) = analyzer
            .resolve_symbol_ref(src, 16, amount_col)
            .expect("amount ref resolves");
        assert_eq!(sym_ref.name, "amount");
        assert_eq!(sym_ref.kind, GdSymbolKind::Parameter);
        assert_eq!(sym_ref.container.as_deref(), Some("apply_hit"));
        assert_eq!(decl_range.start.line, 13);

        // `compute_damage` on line 16 -> declaration on line 9
        let cd_col = line16.find("compute_damage").unwrap() + 1;
        let loc = analyzer
            .goto_definition_in_uri("file:///arena_hero.gd", src, 16, cd_col)
            .expect("compute_damage definition");
        assert_eq!(loc.uri, "file:///arena_hero.gd");
        assert_eq!(loc.range.start.line, 9);

        // 3. Find-references (respects local scope and ignores comments)
        let amount_refs =
            analyzer.find_references("file:///arena_hero.gd", src, 16, amount_col, true);
        assert_eq!(
            amount_refs.len(),
            2,
            "only apply_hit param decl (line 13) + usage (line 16)"
        );
        assert!(
            amount_refs
                .iter()
                .all(|r| r.range.start.line == 13 || r.range.start.line == 16)
        );

        let line6 = src.lines().nth(5).unwrap();
        let hp_col = line6.find("BASE_HP").unwrap() + 1;
        let hp_refs_no_decl =
            analyzer.find_references("file:///arena_hero.gd", src, 6, hp_col, false);
        assert_eq!(
            hp_refs_no_decl.len(),
            2,
            "line 17 + line 22, excluding line 18 comment & line 6 decl"
        );
        assert!(
            hp_refs_no_decl
                .iter()
                .all(|r| r.range.start.line == 17 || r.range.start.line == 22)
        );

        // 4. Signature help: user static func, global builtin, receiver method, and signal.emit
        let sig_user = analyzer
            .signature_help_at(src, 16, line16.find("2.0").unwrap() + 1)
            .expect("user static func signature help");
        assert_eq!(sig_user.active_parameter, 1);
        assert!(sig_user.signatures[0].label.contains("compute_damage"));
        assert_eq!(sig_user.signatures[0].parameters.len(), 2);

        let line17 = src.lines().nth(16).unwrap();
        let sig_builtin = analyzer
            .signature_help_at(src, 17, line17.find("0.0").unwrap() + 1)
            .expect("builtin clamp signature help");
        assert_eq!(sig_builtin.active_parameter, 1);
        assert!(sig_builtin.signatures[0].label.contains("clamp("));

        let line15 = src.lines().nth(14).unwrap();
        let sig_method = analyzer
            .signature_help_at(src, 15, line15.find(", 2").unwrap() + 3)
            .expect("String.substr method signature help");
        assert_eq!(sig_method.active_parameter, 1);
        assert!(
            sig_method
                .signatures
                .iter()
                .any(|s| s.label.starts_with("String.substr"))
        );

        let line19 = src.lines().nth(18).unwrap();
        let sig_signal = analyzer
            .signature_help_at(src, 19, line19.find("upper").unwrap() + 1)
            .expect("signal.emit signature help");
        assert_eq!(sig_signal.active_parameter, 1);
        assert!(
            sig_signal
                .signatures
                .iter()
                .any(|s| s.label.contains("damaged"))
        );
    }

    #[test]
    fn test_vm_hot_loop_inplace_mutations_and_cached_calls() {
        let src = r#"
var total_sum: int = 0
var outer_preserved: int = 0
var array_len: int = 0
var dict_has_last: bool = false

func bump(n: int) -> int:
    return n + 1

func run_hot() -> int:
    var items: Array[int] = []
    var lookup = {}
    var x: int = 777
    for i in range(200):
        items.append(i)
        items[i] += 1
        lookup[str(i)] = items[i]
        var cur = items[i]
        match cur:
            var x when x == 200:
                total_sum += bump(x)
            var x:
                total_sum += x
    outer_preserved = x
    array_len = items.size()
    dict_has_last = lookup.has("199")
    return total_sum
"#;
        let mut vm = GdVm::from_source(src).expect("compile hot-loop vm");
        vm.max_step_budget = 200_000;
        let mut node = make_test_node("HotRunner");
        let res = vm.call_method("run_hot", &[], &mut node).expect("run_hot");
        // Sum of 1..=200 is 20100; when cur == 200 we add bump(200) = 201 -> +1 => 20101.
        assert_eq!(res.return_value, Some(IrValue::I64(20_101)));
        assert_eq!(
            vm.member_vars.get("outer_preserved"),
            Some(&IrValue::I64(777))
        );
        assert_eq!(vm.member_vars.get("array_len"), Some(&IrValue::I64(200)));
        assert_eq!(
            vm.member_vars.get("dict_has_last"),
            Some(&IrValue::Bool(true))
        );
    }

    #[test]
    fn test_lsp_utf8_multibyte_columns_and_streaming_scans() {
        let src = r#"const BONUS: int = 42
func greet(tag: String) -> int:
    var msg: String = "🚀日本語" + tag # BONUS in comment
    var out = clamp(len("🎮✨"), 0, BONUS)
    return out
"#;
        let analyzer = GdLspAnalyzer::new();

        // Line 3: `    var msg: String = "🚀日本語" + tag # BONUS in comment`
        // Char columns: 4 spaces + "var msg: String = " (18) + "\"🚀日本語\"" (6 chars!) + " + " (3) = 31 -> `tag` starts at col 32!
        let line3 = src.lines().nth(2).unwrap();
        let tag_byte = line3.find("tag").unwrap();
        let tag_char_col = line3[..tag_byte].chars().count() + 1;
        assert_ne!(
            tag_byte + 1,
            tag_char_col,
            "multi-byte UTF-8 must make byte offset != char col"
        );

        let (tag_ref, tag_decl) = analyzer
            .resolve_symbol_ref(src, 3, tag_char_col)
            .expect("UTF-8 char-column goto-def");
        assert_eq!(tag_ref.name, "tag");
        assert_eq!(tag_ref.range.start.col, tag_char_col);
        assert_eq!(tag_ref.range.end.col, tag_char_col + 3);
        assert_eq!(tag_decl.start.line, 2);

        // Semantic token for `tag` on line 3 must use exact char column & length 3
        let tokens = analyzer.semantic_tokens(src);
        assert!(tokens.iter().any(|t| {
            t.line == 3
                && t.col == tag_char_col
                && t.length == 3
                && t.token_type == GdSemanticTokenType::Parameter
        }));

        // Line 4: `    var out = clamp(len("🎮✨"), 0, BONUS)`
        // Find-references for BONUS: decl on line 1 + ref on line 4 (NOT line 3 comment!), with exact UTF-8 char col
        let line4 = src.lines().nth(3).unwrap();
        let bonus_col = line4[..line4.find("BONUS").unwrap()].chars().count() + 1;
        let bonus_refs = analyzer.find_references("file:///utf8.gd", src, 4, bonus_col, true);
        assert_eq!(bonus_refs.len(), 2);
        assert!(
            bonus_refs
                .iter()
                .any(|r| r.range.start.line == 4 && r.range.start.col == bonus_col)
        );

        // Hover & signature help at UTF-8 char column on line 4
        let hover_clamp = analyzer
            .hover_at(
                src,
                4,
                line4[..line4.find("clamp").unwrap()].chars().count() + 1,
            )
            .expect("builtin hover");
        assert!(hover_clamp.contents.contains("clamp("));

        let sig = analyzer
            .signature_help_at(src, 4, bonus_col)
            .expect("signature help after UTF-8 string arg");
        assert_eq!(sig.active_parameter, 2);
        assert!(sig.signatures[0].label.contains("clamp("));
    }

    #[test]
    fn parse_simple_gd_value_rejects_excessive_nesting_depth() {
        let deep_array = format!("{}{}{}", "[".repeat(1_024), "1", "]".repeat(1_024));
        let src_arr = format!("extends Node\nconst DEEP = {deep_array}\n");
        let err = parse_gdscript(&src_arr).unwrap_err();
        assert!(
            matches!(err, GdParseError::SyntaxError { ref message, .. } if message.contains("depth")),
            "expected depth error for 1024-deep array const, got {err:?}"
        );

        let mut deep_dict = String::from("1");
        for _ in 0..1_024 {
            deep_dict = format!("{{\"k\":{deep_dict}}}");
        }
        let src_dict = format!("extends Node\n@export var d = {deep_dict}\n");
        let err_dict = parse_gdscript(&src_dict).unwrap_err();
        assert!(
            matches!(err_dict, GdParseError::SyntaxError { ref message, .. } if message.contains("depth")),
            "expected depth error for 1024-deep dict export, got {err_dict:?}"
        );

        // Shallow nesting within MAX_PARSE_DEPTH still succeeds.
        let shallow = format!("{}{}{}", "[".repeat(16), "42", "]".repeat(16));
        let ok_src = format!("extends Node\nconst OK = {shallow}\n");
        assert!(parse_gdscript(&ok_src).is_ok());
    }
}
