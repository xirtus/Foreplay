//! Clean-room Godot 4 `.gdshader` Preprocessor (`#define`, `#undef`, `#ifdef`, `#ifndef`,
//! `#if`, `#elif`, `#else`, `#endif`, `#include`).
//!
//! Mirrors `ShaderPreprocessor` (`servers/rendering/shader_preprocessor.cpp`), adding
//! strict recursion/expansion budgets and deterministic virtual `#include` hooks.

use std::collections::{BTreeMap, HashSet};
use std::fmt;

use super::ast::ShaderCompileError;

/// Maximum `#include` nesting depth to guard against recursive includes.
const MAX_INCLUDE_DEPTH: usize = 32;
/// Maximum macro expansion iterations per line to prevent exponential macro bombs.
const MAX_MACRO_EXPANSIONS_PER_LINE: usize = 256;
/// Maximum output character budget to protect against billion-laughs macro expansion.
const MAX_OUTPUT_BYTES: usize = 4 * 1024 * 1024;

/// Virtual `#include` resolver hook for `.gdshaderinc` files.
///
/// Mirrors Godot's `ShaderInclude` resource resolution without touching the OS filesystem.
pub trait IncludeResolver: fmt::Debug {
    /// Resolve an include path (e.g. `"res://shaders/common.gdshaderinc"`) to its source text.
    fn resolve(&self, path: &str) -> Option<String>;
}

/// Default empty resolver that rejects any `#include` directive.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopIncludeResolver;

impl IncludeResolver for NoopIncludeResolver {
    fn resolve(&self, _path: &str) -> Option<String> {
        None
    }
}

/// In-memory virtual filesystem resolver for `#include` files.
#[derive(Clone, Debug, Default)]
pub struct MapIncludeResolver {
    files: BTreeMap<String, String>,
}

impl MapIncludeResolver {
    #[must_use]
    pub fn new() -> Self {
        Self {
            files: BTreeMap::new(),
        }
    }

    pub fn insert(&mut self, path: impl Into<String>, source: impl Into<String>) -> &mut Self {
        self.files.insert(path.into(), source.into());
        self
    }

    #[must_use]
    pub fn with_file(mut self, path: impl Into<String>, source: impl Into<String>) -> Self {
        self.insert(path, source);
        self
    }
}

impl IncludeResolver for MapIncludeResolver {
    fn resolve(&self, path: &str) -> Option<String> {
        self.files.get(path).cloned()
    }
}

/// Closure-backed `#include` resolver.
pub struct FnIncludeResolver<F>(pub F);

impl<F> fmt::Debug for FnIncludeResolver<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("FnIncludeResolver(..)")
    }
}

impl<F> IncludeResolver for FnIncludeResolver<F>
where
    F: Fn(&str) -> Option<String>,
{
    fn resolve(&self, path: &str) -> Option<String> {
        (self.0)(path)
    }
}

#[derive(Clone, Debug)]
struct MacroDef {
    params: Option<Vec<String>>,
    body: String,
}

#[derive(Clone, Copy, Debug)]
struct CondFrame {
    parent_active: bool,
    branch_taken: bool,
    currently_active: bool,
    seen_else: bool,
    start_line: u32,
}

/// Preprocessor configuration (initial `#define`s and `#include` resolver).
#[derive(Debug)]
pub struct PreprocessOptions<'a> {
    pub defines: BTreeMap<String, String>,
    pub resolver: &'a dyn IncludeResolver,
}

impl Default for PreprocessOptions<'static> {
    fn default() -> Self {
        static NOOP: NoopIncludeResolver = NoopIncludeResolver;
        Self {
            defines: BTreeMap::new(),
            resolver: &NOOP,
        }
    }
}

/// Run the Godot 4 shader preprocessor on `source`.
pub fn preprocess(
    source: &str,
    options: &PreprocessOptions<'_>,
) -> Result<String, ShaderCompileError> {
    let mut macros = BTreeMap::new();
    for (k, v) in &options.defines {
        macros.insert(
            k.clone(),
            MacroDef {
                params: None,
                body: v.clone(),
            },
        );
    }

    let mut include_stack = Vec::new();
    let mut out = String::with_capacity(source.len());
    preprocess_file(
        source,
        "<main>",
        options.resolver,
        &mut macros,
        &mut include_stack,
        &mut out,
    )?;
    Ok(out)
}

fn preprocess_file(
    source: &str,
    file_label: &str,
    resolver: &dyn IncludeResolver,
    macros: &mut BTreeMap<String, MacroDef>,
    include_stack: &mut Vec<String>,
    out: &mut String,
) -> Result<(), ShaderCompileError> {
    if include_stack.len() > MAX_INCLUDE_DEPTH {
        return Err(ShaderCompileError::PreprocessError {
            message: format!("Exceeded maximum #include nesting depth ({MAX_INCLUDE_DEPTH})"),
            line: 1,
        });
    }

    // Strip block and line comments while preserving line count and rejecting unclosed block comments cleanly.
    let uncommented = strip_comments(source)?;
    let logical_lines = join_continuations(&uncommented);

    let mut cond_stack: Vec<CondFrame> = Vec::new();

    for (line_no, raw_line) in logical_lines {
        let active = cond_stack.last().is_none_or(|f| f.currently_active);
        let trimmed = raw_line.trim_start();

        if let Some(after_hash) = trimmed.strip_prefix('#') {
            let directive_str = after_hash.trim();
            let (directive, rest) = split_first_word(directive_str);

            match directive {
                "ifdef" => {
                    let sym = rest.trim();
                    if !is_valid_ident(sym) {
                        return Err(ShaderCompileError::PreprocessError {
                            message: format!("Invalid identifier '{sym}' in #ifdef"),
                            line: line_no,
                        });
                    }
                    let cond = active && macros.contains_key(sym);
                    cond_stack.push(CondFrame {
                        parent_active: active,
                        branch_taken: cond,
                        currently_active: cond,
                        seen_else: false,
                        start_line: line_no,
                    });
                }
                "ifndef" => {
                    let sym = rest.trim();
                    if !is_valid_ident(sym) {
                        return Err(ShaderCompileError::PreprocessError {
                            message: format!("Invalid identifier '{sym}' in #ifndef"),
                            line: line_no,
                        });
                    }
                    let cond = active && !macros.contains_key(sym);
                    cond_stack.push(CondFrame {
                        parent_active: active,
                        branch_taken: cond,
                        currently_active: cond,
                        seen_else: false,
                        start_line: line_no,
                    });
                }
                "if" => {
                    let cond = if active {
                        eval_pp_expr(rest, macros, line_no)? != 0
                    } else {
                        false
                    };
                    cond_stack.push(CondFrame {
                        parent_active: active,
                        branch_taken: cond,
                        currently_active: cond,
                        seen_else: false,
                        start_line: line_no,
                    });
                }
                "elif" => {
                    let frame =
                        cond_stack
                            .last_mut()
                            .ok_or_else(|| ShaderCompileError::PreprocessError {
                                message: "#elif without matching #if/#ifdef".into(),
                                line: line_no,
                            })?;
                    if frame.seen_else {
                        return Err(ShaderCompileError::PreprocessError {
                            message: "#elif after #else".into(),
                            line: line_no,
                        });
                    }
                    if frame.parent_active && !frame.branch_taken {
                        let cond = eval_pp_expr(rest, macros, line_no)? != 0;
                        frame.currently_active = cond;
                        frame.branch_taken = cond;
                    } else {
                        frame.currently_active = false;
                    }
                }
                "else" => {
                    let frame =
                        cond_stack
                            .last_mut()
                            .ok_or_else(|| ShaderCompileError::PreprocessError {
                                message: "#else without matching #if/#ifdef".into(),
                                line: line_no,
                            })?;
                    if frame.seen_else {
                        return Err(ShaderCompileError::PreprocessError {
                            message: "Duplicate #else in conditional block".into(),
                            line: line_no,
                        });
                    }
                    frame.seen_else = true;
                    frame.currently_active = frame.parent_active && !frame.branch_taken;
                    frame.branch_taken = true;
                }
                "endif" => {
                    if cond_stack.pop().is_none() {
                        return Err(ShaderCompileError::PreprocessError {
                            message: "#endif without matching #if/#ifdef".into(),
                            line: line_no,
                        });
                    }
                }
                "define" => {
                    if active {
                        parse_define(rest, macros, line_no)?;
                    }
                }
                "undef" => {
                    if active {
                        let sym = rest.trim();
                        if !is_valid_ident(sym) {
                            return Err(ShaderCompileError::PreprocessError {
                                message: format!("Invalid identifier '{sym}' in #undef"),
                                line: line_no,
                            });
                        }
                        macros.remove(sym);
                    }
                }
                "include" => {
                    if active {
                        let path = parse_include_path(rest, line_no)?;
                        if include_stack.iter().any(|p| p == &path) {
                            return Err(ShaderCompileError::PreprocessError {
                                message: format!(
                                    "Cyclic #include detected for '{path}' (from '{file_label}')"
                                ),
                                line: line_no,
                            });
                        }
                        let included_src = resolver.resolve(&path).ok_or_else(|| {
                            ShaderCompileError::PreprocessError {
                                message: format!("Could not resolve #include \"{path}\""),
                                line: line_no,
                            }
                        })?;
                        include_stack.push(path.clone());
                        preprocess_file(
                            &included_src,
                            &path,
                            resolver,
                            macros,
                            include_stack,
                            out,
                        )?;
                        include_stack.pop();
                    }
                }
                "pragma" | "" => {
                    // Preserve blank line to keep line numbers aligned.
                }
                other => {
                    if active {
                        return Err(ShaderCompileError::PreprocessError {
                            message: format!("Unknown preprocessor directive '#{other}'"),
                            line: line_no,
                        });
                    }
                }
            }

            out.push('\n');
            continue;
        }

        if active {
            let expanded = expand_macros(&raw_line, macros, line_no)?;
            if out.len().saturating_add(expanded.len()) > MAX_OUTPUT_BYTES {
                return Err(ShaderCompileError::PreprocessError {
                    message: "Preprocessed shader exceeded maximum size budget".into(),
                    line: line_no,
                });
            }
            out.push_str(&expanded);
        }
        out.push('\n');
    }

    if let Some(unclosed) = cond_stack.last() {
        return Err(ShaderCompileError::PreprocessError {
            message: format!("Unclosed conditional directive starting at line {}", unclosed.start_line),
            line: unclosed.start_line,
        });
    }

    Ok(())
}

/// Strip `//` and `/* ... */` comments while preserving newlines so line numbers stay exact.
fn strip_comments(source: &str) -> Result<String, ShaderCompileError> {
    let mut out = String::with_capacity(source.len());
    let chars: Vec<char> = source.chars().collect();
    let n = chars.len();
    let mut i = 0;
    let mut line: u32 = 1;
    let mut in_string = false;

    while i < n {
        let ch = chars[i];
        if ch == '\0' {
            return Err(ShaderCompileError::SyntaxError(format!(
                "Unexpected NUL byte at line {line}"
            )));
        }

        if in_string {
            out.push(ch);
            if ch == '\\' && i + 1 < n {
                i += 1;
                out.push(chars[i]);
            } else if ch == '"' {
                in_string = false;
            } else if ch == '\n' {
                line += 1;
                in_string = false;
            }
            i += 1;
            continue;
        }

        if ch == '"' {
            in_string = true;
            out.push(ch);
            i += 1;
            continue;
        }

        if ch == '/' && i + 1 < n && chars[i + 1] == '/' {
            i += 2;
            while i < n && chars[i] != '\n' {
                if chars[i] == '\0' {
                    return Err(ShaderCompileError::SyntaxError(format!(
                        "Unexpected NUL byte at line {line}"
                    )));
                }
                i += 1;
            }
            continue;
        }

        if ch == '/' && i + 1 < n && chars[i + 1] == '*' {
            let start_line = line;
            i += 2;
            let mut closed = false;
            while i + 1 < n {
                if chars[i] == '\n' {
                    line += 1;
                    out.push('\n');
                }
                if chars[i] == '*' && chars[i + 1] == '/' {
                    i += 2;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return Err(ShaderCompileError::SyntaxError(format!(
                    "Unclosed block comment starting at line {start_line}"
                )));
            }
            out.push(' ');
            continue;
        }

        if ch == '\r' {
            i += 1;
            continue;
        }
        if ch == '\n' {
            line += 1;
        }
        out.push(ch);
        i += 1;
    }

    Ok(out)
}

/// Join backslash line continuations (`\` at end of line) while retaining original 1-based line numbers.
fn join_continuations(source: &str) -> Vec<(u32, String)> {
    let mut result = Vec::new();
    let mut current = String::new();
    let mut start_line: u32 = 1;
    let mut line_no: u32 = 0;
    let mut continuing = false;

    for raw in source.split('\n') {
        line_no += 1;
        if !continuing {
            start_line = line_no;
            current.clear();
        }
        if let Some(stripped) = raw.strip_suffix('\\') {
            current.push_str(stripped);
            continuing = true;
        } else {
            current.push_str(raw);
            result.push((start_line, std::mem::take(&mut current)));
            continuing = false;
        }
    }
    if continuing {
        result.push((start_line, current));
    }
    result
}

fn split_first_word(s: &str) -> (&str, &str) {
    let trimmed = s.trim_start();
    let end = trimmed
        .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .unwrap_or(trimmed.len());
    (&trimmed[..end], &trimmed[end..])
}

fn is_valid_ident(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn parse_include_path(rest: &str, line: u32) -> Result<String, ShaderCompileError> {
    let t = rest.trim();
    if let Some(inner) = t.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        if inner.is_empty() {
            return Err(ShaderCompileError::PreprocessError {
                message: "Empty #include path".into(),
                line,
            });
        }
        return Ok(inner.to_string());
    }
    if let Some(inner) = t.strip_prefix('<').and_then(|s| s.strip_suffix('>')) {
        if inner.is_empty() {
            return Err(ShaderCompileError::PreprocessError {
                message: "Empty #include path".into(),
                line,
            });
        }
        return Ok(inner.to_string());
    }
    Err(ShaderCompileError::PreprocessError {
        message: format!("Expected quoted path in #include, found '{t}'"),
        line,
    })
}

fn parse_define(
    rest: &str,
    macros: &mut BTreeMap<String, MacroDef>,
    line: u32,
) -> Result<(), ShaderCompileError> {
    let rest = rest.trim_start();
    let (name, after_name) = split_first_word(rest);
    if !is_valid_ident(name) {
        return Err(ShaderCompileError::PreprocessError {
            message: format!("Invalid macro name '{name}' in #define"),
            line,
        });
    }

    // Function-like macro ONLY if `(` immediately follows the macro name (no whitespace).
    if let Some(after_paren) = after_name.strip_prefix('(') {
        let close_idx = after_paren
            .find(')')
            .ok_or_else(|| ShaderCompileError::PreprocessError {
                message: format!("Unclosed parameter list in #define {name}"),
                line,
            })?;
        let param_str = &after_paren[..close_idx];
        let body = after_paren[close_idx + 1..].trim().to_string();
        let mut params = Vec::new();
        if !param_str.trim().is_empty() {
            for p in param_str.split(',') {
                let p = p.trim();
                if !is_valid_ident(p) {
                    return Err(ShaderCompileError::PreprocessError {
                        message: format!("Invalid macro parameter '{p}' in #define {name}"),
                        line,
                    });
                }
                params.push(p.to_string());
            }
        }
        macros.insert(
            name.to_string(),
            MacroDef {
                params: Some(params),
                body,
            },
        );
    } else {
        let body = after_name.trim().to_string();
        macros.insert(name.to_string(), MacroDef { params: None, body });
    }
    Ok(())
}

fn expand_macros(
    line: &str,
    macros: &BTreeMap<String, MacroDef>,
    line_no: u32,
) -> Result<String, ShaderCompileError> {
    if macros.is_empty() {
        return Ok(line.to_string());
    }
    let mut current = line.to_string();
    let mut iterations = 0;

    loop {
        if iterations >= MAX_MACRO_EXPANSIONS_PER_LINE {
            return Err(ShaderCompileError::PreprocessError {
                message: "Macro expansion limit exceeded (possible recursive macro)".into(),
                line: line_no,
            });
        }
        let mut disabled = HashSet::new();
        let (next, changed) = expand_once(&current, macros, &mut disabled, line_no)?;
        if !changed {
            return Ok(next);
        }
        if next.len() > MAX_OUTPUT_BYTES / 4 {
            return Err(ShaderCompileError::PreprocessError {
                message: "Expanded line exceeded maximum size budget".into(),
                line: line_no,
            });
        }
        current = next;
        iterations += 1;
    }
}

fn expand_once(
    input: &str,
    macros: &BTreeMap<String, MacroDef>,
    disabled: &mut HashSet<String>,
    line_no: u32,
) -> Result<(String, bool), ShaderCompileError> {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    let mut changed = false;

    while i < bytes.len() {
        let b = bytes[i];
        // Skip string literals unchanged
        if b == b'"' {
            out.push('"');
            i += 1;
            while i < bytes.len() {
                let c = input[i..].chars().next().unwrap();
                out.push(c);
                i += c.len_utf8();
                if c == '\\' && i < bytes.len() {
                    let esc = input[i..].chars().next().unwrap();
                    out.push(esc);
                    i += esc.len_utf8();
                } else if c == '"' {
                    break;
                }
            }
            continue;
        }

        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &input[start..i];

            if !disabled.contains(ident)
                && let Some(def) = macros.get(ident)
            {
                if let Some(params) = &def.params {
                    // Skip whitespace before '('
                    let mut look = i;
                    while look < bytes.len() && bytes[look].is_ascii_whitespace() {
                        look += 1;
                    }
                    if look < bytes.len() && bytes[look] == b'(' {
                        let (args, after_call) = parse_macro_args(input, look, line_no)?;
                        if args.len() != params.len() {
                            return Err(ShaderCompileError::PreprocessError {
                                message: format!(
                                    "Macro '{ident}' expects {} argument(s), got {}",
                                    params.len(),
                                    args.len()
                                ),
                                line: line_no,
                            });
                        }
                        let substituted = substitute_params(&def.body, params, &args);
                        out.push_str(&substituted);
                        i = after_call;
                        changed = true;
                        disabled.insert(ident.to_string());
                        continue;
                    }
                } else {
                    out.push_str(&def.body);
                    changed = true;
                    disabled.insert(ident.to_string());
                    continue;
                }
            }

            out.push_str(ident);
            continue;
        }

        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    Ok((out, changed))
}

fn parse_macro_args(
    input: &str,
    open_paren_idx: usize,
    line_no: u32,
) -> Result<(Vec<String>, usize), ShaderCompileError> {
    let bytes = input.as_bytes();
    let mut i = open_paren_idx + 1;
    let mut depth: i32 = 1;
    let mut args = Vec::new();
    let mut arg_start = i;

    while i < bytes.len() {
        let ch = input[i..].chars().next().unwrap();
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    let tail = input[arg_start..i].trim();
                    if !(args.is_empty() && tail.is_empty()) {
                        args.push(tail.to_string());
                    }
                    return Ok((args, i + 1));
                }
            }
            ',' if depth == 1 => {
                args.push(input[arg_start..i].trim().to_string());
                arg_start = i + 1;
            }
            _ => {}
        }
        i += ch.len_utf8();
    }

    Err(ShaderCompileError::PreprocessError {
        message: "Unclosed macro invocation argument list".into(),
        line: line_no,
    })
}

fn substitute_params(body: &str, params: &[String], args: &[String]) -> String {
    let bytes = body.as_bytes();
    let mut out = String::with_capacity(body.len());
    let mut i = 0;

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &body[start..i];
            if let Some(pos) = params.iter().position(|p| p == ident) {
                out.push_str(&args[pos]);
            } else {
                out.push_str(ident);
            }
        } else {
            let ch = body[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }

    out
}

/// Evaluate a `#if` / `#elif` integer constant expression supporting `defined(X)`, `defined X`,
/// integer literals, `||`, `&&`, `==`, `!=`, `<`, `<=`, `>`, `>=`, `+`, `-`, `*`, `/`, `!`, `(...)`.
fn eval_pp_expr(
    expr_str: &str,
    macros: &BTreeMap<String, MacroDef>,
    line: u32,
) -> Result<i64, ShaderCompileError> {
    let tokens = tokenize_pp_expr(expr_str, macros, line)?;
    let mut parser = PpExprParser {
        tokens: &tokens,
        pos: 0,
        line,
        depth: 0,
    };
    let val = parser.parse_or()?;
    Ok(val)
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum PpTok {
    Int(i64),
    OrOr,
    AndAnd,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Plus,
    Minus,
    Star,
    Slash,
    Bang,
    LParen,
    RParen,
}

fn tokenize_pp_expr(
    s: &str,
    macros: &BTreeMap<String, MacroDef>,
    line: u32,
) -> Result<Vec<PpTok>, ShaderCompileError> {
    // First evaluate `defined(SYM)` and `defined SYM` before macro expansion
    let resolved = replace_defined_ops(s, macros, line)?;
    let expanded = expand_macros(&resolved, macros, line)?;
    let bytes = expanded.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b.is_ascii_digit() {
            let start = i;
            if b == b'0' && i + 1 < bytes.len() && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X') {
                i += 2;
                while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
                    i += 1;
                }
                let val = i64::from_str_radix(&expanded[start + 2..i], 16).unwrap_or(0);
                out.push(PpTok::Int(val));
            } else {
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let val = expanded[start..i].parse::<i64>().unwrap_or(0);
                out.push(PpTok::Int(val));
            }
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &expanded[start..i];
            // Unresolved identifiers evaluate to 0 per C/GLSL preprocessor rules
            let val = match ident {
                "true" => 1,
                _ => 0,
            };
            out.push(PpTok::Int(val));
            continue;
        }

        if i + 1 < bytes.len() {
            let two_tok = match &bytes[i..i + 2] {
                b"||" => Some(PpTok::OrOr),
                b"&&" => Some(PpTok::AndAnd),
                b"==" => Some(PpTok::Eq),
                b"!=" => Some(PpTok::Ne),
                b"<=" => Some(PpTok::Le),
                b">=" => Some(PpTok::Ge),
                _ => None,
            };
            if let Some(tok) = two_tok {
                out.push(tok);
                i += 2;
                continue;
            }
        }

        match b {
            b'<' => out.push(PpTok::Lt),
            b'>' => out.push(PpTok::Gt),
            b'+' => out.push(PpTok::Plus),
            b'-' => out.push(PpTok::Minus),
            b'*' => out.push(PpTok::Star),
            b'/' => out.push(PpTok::Slash),
            b'!' => out.push(PpTok::Bang),
            b'(' => out.push(PpTok::LParen),
            b')' => out.push(PpTok::RParen),
            _ => {
                let ch = expanded[i..].chars().next().unwrap_or('?');
                return Err(ShaderCompileError::PreprocessError {
                    message: format!("Unexpected token '{ch}' in #if expression"),
                    line,
                });
            }
        }
        i += 1;
    }

    Ok(out)
}

fn replace_defined_ops(
    s: &str,
    macros: &BTreeMap<String, MacroDef>,
    line: u32,
) -> Result<String, ShaderCompileError> {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &s[start..i];
            if ident == "defined" {
                while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                let paren = i < bytes.len() && bytes[i] == b'(';
                if paren {
                    i += 1;
                    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                        i += 1;
                    }
                }
                let sym_start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let sym = &s[sym_start..i];
                if !is_valid_ident(sym) {
                    return Err(ShaderCompileError::PreprocessError {
                        message: "Expected identifier after 'defined'".into(),
                        line,
                    });
                }
                if paren {
                    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                        i += 1;
                    }
                    if i >= bytes.len() || bytes[i] != b')' {
                        return Err(ShaderCompileError::PreprocessError {
                            message: "Expected ')' after defined(identifier)".into(),
                            line,
                        });
                    }
                    i += 1;
                }
                out.push(if macros.contains_key(sym) { '1' } else { '0' });
            } else {
                out.push_str(ident);
            }
        } else {
            let ch = s[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }

    Ok(out)
}

struct PpExprParser<'a> {
    tokens: &'a [PpTok],
    pos: usize,
    line: u32,
    depth: usize,
}

impl<'a> PpExprParser<'a> {
    fn peek(&self) -> Option<&PpTok> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<PpTok> {
        let tok = self.tokens.get(self.pos).cloned()?;
        self.pos += 1;
        Some(tok)
    }

    fn parse_or(&mut self) -> Result<i64, ShaderCompileError> {
        let mut lhs = self.parse_and()?;
        while matches!(self.peek(), Some(PpTok::OrOr)) {
            self.next();
            let rhs = self.parse_and()?;
            lhs = i64::from(lhs != 0 || rhs != 0);
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<i64, ShaderCompileError> {
        let mut lhs = self.parse_eq()?;
        while matches!(self.peek(), Some(PpTok::AndAnd)) {
            self.next();
            let rhs = self.parse_eq()?;
            lhs = i64::from(lhs != 0 && rhs != 0);
        }
        Ok(lhs)
    }

    fn parse_eq(&mut self) -> Result<i64, ShaderCompileError> {
        let mut lhs = self.parse_rel()?;
        loop {
            match self.peek() {
                Some(PpTok::Eq) => {
                    self.next();
                    let rhs = self.parse_rel()?;
                    lhs = i64::from(lhs == rhs);
                }
                Some(PpTok::Ne) => {
                    self.next();
                    let rhs = self.parse_rel()?;
                    lhs = i64::from(lhs != rhs);
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_rel(&mut self) -> Result<i64, ShaderCompileError> {
        let mut lhs = self.parse_add()?;
        loop {
            match self.peek() {
                Some(PpTok::Lt) => {
                    self.next();
                    let rhs = self.parse_add()?;
                    lhs = i64::from(lhs < rhs);
                }
                Some(PpTok::Le) => {
                    self.next();
                    let rhs = self.parse_add()?;
                    lhs = i64::from(lhs <= rhs);
                }
                Some(PpTok::Gt) => {
                    self.next();
                    let rhs = self.parse_add()?;
                    lhs = i64::from(lhs > rhs);
                }
                Some(PpTok::Ge) => {
                    self.next();
                    let rhs = self.parse_add()?;
                    lhs = i64::from(lhs >= rhs);
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<i64, ShaderCompileError> {
        let mut lhs = self.parse_mul()?;
        loop {
            match self.peek() {
                Some(PpTok::Plus) => {
                    self.next();
                    lhs = lhs.wrapping_add(self.parse_mul()?);
                }
                Some(PpTok::Minus) => {
                    self.next();
                    lhs = lhs.wrapping_sub(self.parse_mul()?);
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<i64, ShaderCompileError> {
        let mut lhs = self.parse_unary()?;
        loop {
            match self.peek() {
                Some(PpTok::Star) => {
                    self.next();
                    lhs = lhs.wrapping_mul(self.parse_unary()?);
                }
                Some(PpTok::Slash) => {
                    self.next();
                    let rhs = self.parse_unary()?;
                    lhs = if rhs == 0 { 0 } else { lhs.wrapping_div(rhs) };
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<i64, ShaderCompileError> {
        if self.depth > 64 {
            return Err(ShaderCompileError::PreprocessError {
                message: "Preprocessor expression nesting depth exceeded".into(),
                line: self.line,
            });
        }
        self.depth += 1;
        let res = match self.peek() {
            Some(PpTok::Bang) => {
                self.next();
                let v = self.parse_unary()?;
                Ok(i64::from(v == 0))
            }
            Some(PpTok::Minus) => {
                self.next();
                let v = self.parse_unary()?;
                Ok(v.wrapping_neg())
            }
            Some(PpTok::Plus) => {
                self.next();
                self.parse_unary()
            }
            Some(PpTok::LParen) => {
                self.next();
                let v = self.parse_or()?;
                if !matches!(self.next(), Some(PpTok::RParen)) {
                    return Err(ShaderCompileError::PreprocessError {
                        message: "Expected ')' in #if expression".into(),
                        line: self.line,
                    });
                }
                Ok(v)
            }
            Some(PpTok::Int(v)) => {
                let val = *v;
                self.next();
                Ok(val)
            }
            _ => Err(ShaderCompileError::PreprocessError {
                message: "Invalid #if constant expression".into(),
                line: self.line,
            }),
        };
        self.depth -= 1;
        res
    }
}
