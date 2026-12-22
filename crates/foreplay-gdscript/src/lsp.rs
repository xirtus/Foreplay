//! Godot 4 GDScript Language Server Protocol (LSP) analyzer.
//!
//! Mirrors `GDScriptLanguageProtocol` (`modules/gdscript/language_server/`), providing
//! document symbols, syntax/type diagnostics, context-aware completions, hover tooltips,
//! semantic tokens, scope-aware go-to-definition (`GdSymbolRef` -> declaration range),
//! find-references, and signature help for user functions and `builtins_catalog` methods.

use crate::builtins_catalog::{
    builtin_catalog, builtin_docs_for_name, find_builtin_doc, is_known_builtin,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

/// Line/column position (1-indexed, character-based).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct GdPosition {
    pub line: usize,
    pub col: usize,
}

/// Span range within a document.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct GdRange {
    pub start: GdPosition,
    pub end: GdPosition,
}

/// Symbol kind in the GDScript document outline.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum GdSymbolKind {
    Class,
    Function,
    Variable,
    Constant,
    Property,
    Signal,
    Enum,
    Parameter,
}

/// Document symbol representation.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct GdSymbol {
    pub name: String,
    pub kind: GdSymbolKind,
    pub detail: Option<String>,
    pub range: GdRange,
    pub children: Vec<GdSymbol>,
}

/// A resolved reference to a symbol occurrence in a GDScript document.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct GdSymbolRef {
    pub name: String,
    pub range: GdRange,
    pub kind: GdSymbolKind,
    /// Enclosing function name for parameters and local variables, or `None` for top-level symbols.
    pub container: Option<String>,
    pub is_declaration: bool,
}

/// Diagnostic severity level.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum GdDiagnosticSeverity {
    Error,
    Warning,
    Information,
    Hint,
}

/// Diagnostic message produced during static analysis.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct GdDiagnostic {
    pub range: GdRange,
    pub severity: GdDiagnosticSeverity,
    pub message: String,
    pub code: Option<String>,
}

/// Complete result of analyzing a GDScript source document.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct GdDocumentAnalysis {
    pub uri: String,
    pub symbols: Vec<GdSymbol>,
    pub diagnostics: Vec<GdDiagnostic>,
    pub executable_lines: Vec<usize>,
}

/// Kind of auto-completion suggestion.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum GdCompletionKind {
    Function,
    Method,
    Variable,
    Property,
    Keyword,
    Annotation,
    Class,
    Constant,
    Snippet,
}

/// Auto-completion item.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct GdCompletionItem {
    pub label: String,
    pub kind: GdCompletionKind,
    pub detail: Option<String>,
    pub documentation: Option<String>,
    pub insert_text: Option<String>,
}

/// Tooltip documentation returned for hover requests.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct GdHoverInfo {
    pub contents: String,
    pub range: Option<GdRange>,
}

/// Location reference for go-to-definition and find-references.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct GdLocation {
    pub uri: String,
    pub range: GdRange,
}

/// LSP Semantic Token classification for GDScript 2.0 syntax highlighting.
#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum GdSemanticTokenType {
    Keyword = 0,
    Annotation = 1,
    Type = 2,
    Class = 3,
    Function = 4,
    Method = 5,
    Parameter = 6,
    Variable = 7,
    Property = 8,
    Constant = 9,
    Signal = 10,
    Enum = 11,
    Number = 12,
    String = 13,
    Comment = 14,
    Operator = 15,
}

impl GdSemanticTokenType {
    /// Stable LSP semantic token legend index.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

/// Bitflag modifiers attached to a semantic token.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum GdSemanticTokenModifier {
    Declaration,
    Static,
    Readonly,
    DefaultLibrary,
}

impl GdSemanticTokenModifier {
    #[must_use]
    pub const fn bit(self) -> u32 {
        match self {
            Self::Declaration => 1 << 0,
            Self::Static => 1 << 1,
            Self::Readonly => 1 << 2,
            Self::DefaultLibrary => 1 << 3,
        }
    }
}

/// A single semantic token positioned at 1-indexed `(line, col)` with character length.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct GdSemanticToken {
    pub line: usize,
    pub col: usize,
    pub length: usize,
    pub token_type: GdSemanticTokenType,
    pub modifiers: u32,
}

/// Encodes semantic tokens into the standard LSP 5-integer delta stream
/// `[deltaLine, deltaStartChar, length, tokenType, tokenModifiers]`.
#[must_use]
pub fn encode_semantic_tokens_delta(tokens: &[GdSemanticToken]) -> Vec<u32> {
    let mut out = Vec::with_capacity(tokens.len() * 5);
    let mut prev_line = 0usize;
    let mut prev_col = 0usize;
    for tok in tokens {
        let cur_line = tok.line.saturating_sub(1);
        let cur_col = tok.col.saturating_sub(1);
        let delta_line = cur_line.saturating_sub(prev_line);
        let delta_col = if delta_line == 0 {
            cur_col.saturating_sub(prev_col)
        } else {
            cur_col
        };
        out.push(delta_line as u32);
        out.push(delta_col as u32);
        out.push(tok.length as u32);
        out.push(tok.token_type.as_u32());
        out.push(tok.modifiers);
        prev_line = cur_line;
        prev_col = cur_col;
    }
    out
}

/// Individual parameter entry inside `GdSignatureInfo`.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct GdParameterInfo {
    pub label: String,
    pub documentation: Option<String>,
}

/// Callable signature presented by LSP signature help.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct GdSignatureInfo {
    pub label: String,
    pub documentation: Option<String>,
    pub parameters: Vec<GdParameterInfo>,
}

/// Result of an LSP `textDocument/signatureHelp` query.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct GdSignatureHelp {
    pub signatures: Vec<GdSignatureInfo>,
    pub active_signature: usize,
    pub active_parameter: usize,
}

/// Internal scope index built from a GDScript document for go-to-definition, references,
/// semantic tokens, and signature help.
struct DocumentIndex {
    symbols: Vec<GdSymbol>,
    /// Function scope line intervals: `(func_name, start_line, end_line_inclusive)`
    func_scopes: Vec<(String, usize, usize)>,
    /// Map of static function names
    static_funcs: HashSet<String>,
    /// Variable/property/const declared type names (for receiver-aware signature help)
    var_type_names: BTreeMap<String, String>,
    /// Top-level identifier declaration ranges `name -> (kind, GdRange)`
    top_decls: BTreeMap<String, (GdSymbolKind, GdRange)>,
    /// Function-scoped parameter/local declaration ranges `func_name -> (name -> (kind, GdRange))`
    local_decls: BTreeMap<String, BTreeMap<String, (GdSymbolKind, GdRange)>>,
}

/// Static analyzer implementing GDScript 2.0 LSP services.
#[derive(Clone, Default, Debug)]
pub struct GdLspAnalyzer;

impl GdLspAnalyzer {
    pub fn new() -> Self {
        Self
    }

    /// Analyzes a GDScript document, generating symbols, diagnostics, and executable lines.
    pub fn analyze_document(&self, uri: &str, source: &str) -> GdDocumentAnalysis {
        let index = self.build_index(source);
        let mut diagnostics = Vec::new();
        let mut executable_lines = Vec::new();

        // Borrow declared symbol names (top-level + children) directly from `index.symbols`
        let mut known_symbols: HashSet<&str> = HashSet::with_capacity(index.symbols.len() * 2);
        for s in &index.symbols {
            known_symbols.insert(s.name.as_str());
            for child in &s.children {
                known_symbols.insert(child.name.as_str());
            }
        }

        let mut in_function = false;
        for (idx, raw_line) in source.lines().enumerate() {
            let line_num = idx + 1;
            let trimmed = strip_comment_preserve(raw_line).trim();
            if trimmed.is_empty() {
                continue;
            }

            let indent = raw_line.len() - raw_line.trim_start().len();
            if indent == 0 {
                in_function = trimmed.starts_with("func ") || trimmed.starts_with("static func ");
            } else if in_function && trimmed != "pass" {
                executable_lines.push(line_num);
            }

            // Check mismatched parentheses outside string literals
            let (open_parens, close_parens) = count_parens_outside_strings(trimmed);
            if open_parens != close_parens {
                diagnostics.push(GdDiagnostic {
                    range: line_span(line_num, 1, raw_line.chars().count() + 1),
                    severity: GdDiagnosticSeverity::Error,
                    message: "Unbalanced parentheses".into(),
                    code: Some("SYNTAX_ERROR".into()),
                });
            }

            // Check undefined bare identifiers in simple calls (skip annotations, declarations, control flow)
            if let Some(call_start) = trimmed.find('(')
                && !trimmed.starts_with('@')
                && !trimmed.starts_with("func ")
                && !trimmed.starts_with("static func ")
                && !trimmed.starts_with("signal ")
                && !trimmed.starts_with("if ")
                && !trimmed.starts_with("elif ")
                && !trimmed.starts_with("while ")
                && !trimmed.starts_with("for ")
                && !trimmed.starts_with("match ")
                && !trimmed.starts_with("return")
            {
                let ident = trimmed[..call_start].trim();
                let clean_ident = ident.split('.').next_back().unwrap_or(ident);
                if !clean_ident.is_empty()
                    && clean_ident
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                    && !known_symbols.contains(clean_ident)
                    && !is_known_builtin(clean_ident)
                    && !is_keyword(clean_ident)
                    && !is_builtin_type(clean_ident)
                {
                    let col_1 = find_char_col(raw_line, clean_ident).unwrap_or(1);
                    diagnostics.push(GdDiagnostic {
                        range: line_span(line_num, col_1, col_1 + clean_ident.len()),
                        severity: GdDiagnosticSeverity::Warning,
                        message: format!("Unresolved function or identifier '{clean_ident}'"),
                        code: Some("UNRESOLVED_IDENTIFIER".into()),
                    });
                }
            }
        }

        GdDocumentAnalysis {
            uri: uri.to_string(),
            symbols: index.symbols,
            diagnostics,
            executable_lines,
        }
    }

    /// Provides context-aware completions at the given 1-indexed `(line, col)` position.
    pub fn complete_at(&self, source: &str, line: usize, col: usize) -> Vec<GdCompletionItem> {
        let Some(cur_line) = line.checked_sub(1).and_then(|i| source.lines().nth(i)) else {
            return Vec::new();
        };

        let byte_cut = char_col_to_byte_end(cur_line, col);
        let trimmed_prefix = cur_line[..byte_cut].trim_end();

        // 1. After dot -> Member / method completions
        if trimmed_prefix.ends_with('.') {
            return builtin_catalog()
                .iter()
                .filter(|b| b.receiver.is_some())
                .map(|b| GdCompletionItem {
                    label: b.name.clone(),
                    kind: GdCompletionKind::Method,
                    detail: Some(b.signature.clone()),
                    documentation: Some(b.doc.clone()),
                    insert_text: Some(format!("{}(", b.name)),
                })
                .collect();
        }

        // 2. After '@' -> Annotations
        if trimmed_prefix.ends_with('@') {
            return ANNOTATIONS
                .iter()
                .map(|&(name, doc)| GdCompletionItem {
                    label: format!("@{name}"),
                    kind: GdCompletionKind::Annotation,
                    detail: Some(format!("@{name}")),
                    documentation: Some(doc.to_string()),
                    insert_text: Some(name.to_string()),
                })
                .collect();
        }

        // 3. General completions: Keywords, Global Builtins, Document Symbols
        let mut items = Vec::with_capacity(COMPLETION_KEYWORDS.len() + 64);

        for &kw in COMPLETION_KEYWORDS {
            items.push(GdCompletionItem {
                label: kw.to_string(),
                kind: GdCompletionKind::Keyword,
                detail: Some(format!("GDScript keyword '{kw}'")),
                documentation: None,
                insert_text: Some(kw.to_string()),
            });
        }

        for b in builtin_catalog() {
            if b.receiver.is_none() {
                items.push(GdCompletionItem {
                    label: b.name.clone(),
                    kind: GdCompletionKind::Function,
                    detail: Some(b.signature.clone()),
                    documentation: Some(b.doc.clone()),
                    insert_text: Some(format!("{}(", b.name)),
                });
            }
        }

        // Document symbols (index-only; skips full diagnostics pass)
        for sym in self.build_index(source).symbols {
            let kind = match sym.kind {
                GdSymbolKind::Class | GdSymbolKind::Enum => GdCompletionKind::Class,
                GdSymbolKind::Function | GdSymbolKind::Signal => GdCompletionKind::Function,
                GdSymbolKind::Variable | GdSymbolKind::Parameter => GdCompletionKind::Variable,
                GdSymbolKind::Constant => GdCompletionKind::Constant,
                GdSymbolKind::Property => GdCompletionKind::Property,
            };
            items.push(GdCompletionItem {
                label: sym.name.clone(),
                kind,
                detail: sym.detail,
                documentation: None,
                insert_text: Some(sym.name),
            });
        }

        items
    }

    /// Provides hover information for the symbol under the cursor.
    pub fn hover_at(&self, source: &str, line: usize, col: usize) -> Option<GdHoverInfo> {
        let (word, ref_range) = extract_word_with_range(source, line, col)?;

        // 1. Check built-ins (O(1) lookup)
        if let Some(b) = find_builtin_doc(word) {
            let recv_str = b.receiver.as_deref().unwrap_or("");
            let dot = if recv_str.is_empty() { "" } else { "." };
            let contents = format!(
                "```gdscript\n{recv_str}{dot}{}\n```\n\n{}\n\n**Returns:** `{}`",
                b.signature, b.doc, b.return_type
            );
            return Some(GdHoverInfo {
                contents,
                range: None,
            });
        }

        // 2. Fast-path keywords & annotations before indexing
        if is_keyword(word) {
            return Some(GdHoverInfo {
                contents: format!("**GDScript keyword**: `{word}`"),
                range: None,
            });
        }
        if word.starts_with('@') {
            return None;
        }

        // 3. Check document symbols (scope-aware)
        let index = self.build_index(source);
        if let Some((sym_ref, decl_range)) = resolve_word_with_index(&index, word, ref_range, line)
        {
            let detail =
                find_symbol_detail(&index.symbols, &sym_ref.name, sym_ref.container.as_deref())
                    .unwrap_or("");
            let contents = format!(
                "```gdscript\n{:?}: {}\n```\n{}",
                sym_ref.kind, sym_ref.name, detail
            );
            return Some(GdHoverInfo {
                contents,
                range: Some(decl_range),
            });
        }

        None
    }

    /// Resolves the symbol reference under `(line, col)` to `(GdSymbolRef, declaration_range)`.
    pub fn resolve_symbol_ref(
        &self,
        source: &str,
        line: usize,
        col: usize,
    ) -> Option<(GdSymbolRef, GdRange)> {
        let (word, ref_range) = extract_word_with_range(source, line, col)?;
        if word.starts_with('@') || is_keyword(word) {
            return None;
        }
        let index = self.build_index(source);
        resolve_word_with_index(&index, word, ref_range, line)
    }

    fn resolve_symbol_ref_with_index(
        &self,
        index: &DocumentIndex,
        source: &str,
        line: usize,
        col: usize,
    ) -> Option<(GdSymbolRef, GdRange)> {
        let (word, ref_range) = extract_word_with_range(source, line, col)?;
        resolve_word_with_index(index, word, ref_range, line)
    }

    /// Finds the declaration location of the symbol under the cursor (empty URI).
    pub fn goto_definition(&self, source: &str, line: usize, col: usize) -> Option<GdLocation> {
        self.goto_definition_in_uri("", source, line, col)
    }

    /// Finds the declaration location of the symbol under the cursor with an explicit document URI.
    pub fn goto_definition_in_uri(
        &self,
        uri: &str,
        source: &str,
        line: usize,
        col: usize,
    ) -> Option<GdLocation> {
        let (_, decl_range) = self.resolve_symbol_ref(source, line, col)?;
        Some(GdLocation {
            uri: uri.to_string(),
            range: decl_range,
        })
    }

    /// Finds all symbol references (`GdSymbolRef`) to the declaration under `(line, col)`,
    /// respecting comments, strings, and local function scopes.
    pub fn find_symbol_references(
        &self,
        source: &str,
        line: usize,
        col: usize,
        include_declaration: bool,
    ) -> Vec<GdSymbolRef> {
        let index = self.build_index(source);
        let Some((target_ref, decl_range)) =
            self.resolve_symbol_ref_with_index(&index, source, line, col)
        else {
            return Vec::new();
        };

        let target_name = target_ref.name.as_str();
        let target_scope = target_ref.container.as_deref();
        let mut refs = Vec::new();

        for (line_idx, raw_line) in source.lines().enumerate() {
            if !raw_line.contains(target_name) {
                continue;
            }
            let line_num = line_idx + 1;
            let cur_func = index.enclosing_func(line_num);

            // If target is function-scoped, skip lines outside that function
            if let Some(scope_fn) = target_scope
                && cur_func != Some(scope_fn)
            {
                continue;
            }
            // If target is top-level, skip lines inside a function that shadows it with a local/param
            if target_scope.is_none()
                && let Some(fn_name) = cur_func
                && index.get_local(fn_name, target_name).is_some()
            {
                continue;
            }

            for_each_line_ident(raw_line, line_num, |ident, range| {
                if ident == target_name {
                    let is_decl = range == decl_range;
                    if !is_decl || include_declaration {
                        refs.push(GdSymbolRef {
                            name: target_ref.name.clone(),
                            range,
                            kind: target_ref.kind,
                            container: target_ref.container.clone(),
                            is_declaration: is_decl,
                        });
                    }
                }
                true
            });
        }

        refs
    }

    /// Finds all `GdLocation`s referencing the symbol under `(line, col)`.
    pub fn find_references(
        &self,
        uri: &str,
        source: &str,
        line: usize,
        col: usize,
        include_declaration: bool,
    ) -> Vec<GdLocation> {
        self.find_symbol_references(source, line, col, include_declaration)
            .into_iter()
            .map(|r| GdLocation {
                uri: uri.to_string(),
                range: r.range,
            })
            .collect()
    }

    /// Produces classified semantic tokens for syntax highlighting across the entire document.
    pub fn semantic_tokens(&self, source: &str) -> Vec<GdSemanticToken> {
        let index = self.build_index(source);
        let mut tokens = Vec::new();

        for (line_idx, raw_line) in source.lines().enumerate() {
            let line_num = line_idx + 1;
            let enclosing = index.enclosing_func(line_num);
            let mut iter = raw_line.char_indices().enumerate().peekable();
            let mut prev_ch: Option<char> = None;

            while let Some((ci, (byte_pos, ch))) = iter.next() {
                let col_1 = ci + 1;

                if ch.is_whitespace() {
                    prev_ch = Some(ch);
                    continue;
                }

                // Comment to end of line
                if ch == '#' {
                    tokens.push(GdSemanticToken {
                        line: line_num,
                        col: col_1,
                        length: 1 + iter.count(),
                        token_type: GdSemanticTokenType::Comment,
                        modifiers: 0,
                    });
                    break;
                }

                // String literal
                if ch == '"' || ch == '\'' {
                    let quote = ch;
                    let mut end_ci = ci + 1;
                    let mut last_c = ch;
                    while let Some((nci, (_, c))) = iter.next() {
                        end_ci = nci + 1;
                        last_c = c;
                        if c == '\\' {
                            if let Some((eci, (_, ec))) = iter.next() {
                                end_ci = eci + 1;
                                last_c = ec;
                            }
                            continue;
                        }
                        if c == quote {
                            break;
                        }
                    }
                    tokens.push(GdSemanticToken {
                        line: line_num,
                        col: col_1,
                        length: end_ci - ci,
                        token_type: GdSemanticTokenType::String,
                        modifiers: 0,
                    });
                    prev_ch = Some(last_c);
                    continue;
                }

                // Annotation (`@export`, `@onready`, `@icon`, ...)
                if ch == '@' {
                    let mut end_ci = ci + 1;
                    let mut last_c = ch;
                    while let Some((nci, (_, c))) =
                        iter.next_if(|&(_, (_, c))| c.is_ascii_alphanumeric() || c == '_')
                    {
                        end_ci = nci + 1;
                        last_c = c;
                    }
                    tokens.push(GdSemanticToken {
                        line: line_num,
                        col: col_1,
                        length: end_ci - ci,
                        token_type: GdSemanticTokenType::Annotation,
                        modifiers: 0,
                    });
                    prev_ch = Some(last_c);
                    continue;
                }

                // Numeric literal
                if ch.is_ascii_digit() {
                    let mut end_ci = ci + 1;
                    let mut last_c = ch;
                    while let Some((nci, (_, c))) = iter
                        .next_if(|&(_, (_, c))| c.is_ascii_alphanumeric() || c == '.' || c == '_')
                    {
                        end_ci = nci + 1;
                        last_c = c;
                    }
                    tokens.push(GdSemanticToken {
                        line: line_num,
                        col: col_1,
                        length: end_ci - ci,
                        token_type: GdSemanticTokenType::Number,
                        modifiers: 0,
                    });
                    prev_ch = Some(last_c);
                    continue;
                }

                // Identifier or Keyword
                if ch.is_ascii_alphabetic() || ch == '_' {
                    let prev_is_dot = prev_ch == Some('.');
                    let mut end_ci = ci + 1;
                    let mut end_byte = byte_pos + ch.len_utf8();
                    let mut last_c = ch;
                    while let Some((nci, (nbi, nc))) =
                        iter.next_if(|&(_, (_, c))| c.is_ascii_alphanumeric() || c == '_')
                    {
                        end_ci = nci + 1;
                        end_byte = nbi + nc.len_utf8();
                        last_c = nc;
                    }
                    let word = &raw_line[byte_pos..end_byte];
                    let next_is_paren = matches!(iter.peek(), Some(&(_, (_, '('))));

                    let (token_type, modifiers) = classify_semantic_word(
                        word,
                        line_num,
                        col_1,
                        prev_is_dot,
                        next_is_paren,
                        enclosing,
                        &index,
                    );
                    tokens.push(GdSemanticToken {
                        line: line_num,
                        col: col_1,
                        length: end_ci - ci,
                        token_type,
                        modifiers,
                    });
                    prev_ch = Some(last_c);
                    continue;
                }

                // Operators
                if matches!(
                    ch,
                    '+' | '-' | '*' | '/' | '%' | '=' | '!' | '<' | '>' | '&' | '|' | '^' | '~'
                ) {
                    let mut length = 1;
                    let mut last_c = ch;
                    if let Some((_, (_, c))) =
                        iter.next_if(|&(_, (_, c))| matches!(c, '=' | '>' | '&' | '|'))
                    {
                        length = 2;
                        last_c = c;
                    }
                    tokens.push(GdSemanticToken {
                        line: line_num,
                        col: col_1,
                        length,
                        token_type: GdSemanticTokenType::Operator,
                        modifiers: 0,
                    });
                    prev_ch = Some(last_c);
                    continue;
                }

                prev_ch = Some(ch);
            }
        }

        tokens
    }

    /// Computes LSP signature help for the active call expression enclosing `(line, col)`,
    /// supporting user functions (including `static func`), signals, and `builtins_catalog`
    /// functions & receiver methods.
    pub fn signature_help_at(
        &self,
        source: &str,
        line: usize,
        col: usize,
    ) -> Option<GdSignatureHelp> {
        let cur_line = line.checked_sub(1).and_then(|i| source.lines().nth(i))?;
        let byte_cut = char_col_to_byte_end(cur_line, col);
        let prefix = strip_comment_preserve(&cur_line[..byte_cut]);

        let call_ctx = find_enclosing_call(prefix)?;
        let index = self.build_index(source);
        let mut signatures = Vec::new();

        // 1. User-defined functions in this document
        if call_ctx.receiver.is_none() || call_ctx.receiver == Some("self") {
            for sym in &index.symbols {
                if sym.kind == GdSymbolKind::Function && sym.name == call_ctx.callee {
                    let label = sym
                        .detail
                        .clone()
                        .unwrap_or_else(|| format!("{}()", sym.name));
                    let parameters = sym
                        .children
                        .iter()
                        .filter(|c| c.kind == GdSymbolKind::Parameter)
                        .map(|p| GdParameterInfo {
                            label: p.detail.clone().unwrap_or_else(|| p.name.clone()),
                            documentation: None,
                        })
                        .collect();
                    let doc = if index.static_funcs.contains(&sym.name) {
                        Some("User-defined static function".into())
                    } else {
                        Some("User-defined function".into())
                    };
                    signatures.push(GdSignatureInfo {
                        label,
                        documentation: doc,
                        parameters,
                    });
                }
            }
        }

        // 2. User-defined signal `.emit(...)`
        if call_ctx.callee == "emit"
            && let Some(recv) = call_ctx.receiver
            && let Some(sig_sym) = index
                .symbols
                .iter()
                .find(|s| s.kind == GdSymbolKind::Signal && s.name == recv)
        {
            let sig_detail = sig_sym.detail.as_deref().unwrap_or(recv);
            let params = parse_sig_params(sig_detail);
            signatures.push(GdSignatureInfo {
                label: format!("signal {sig_detail}"),
                documentation: Some(format!("Emits user-defined signal '{recv}'")),
                parameters: params,
            });
        }

        // 3. Built-ins catalog (O(1) lookup by callee name)
        let inferred_recv_type = call_ctx
            .receiver
            .and_then(|r| infer_receiver_type(r, &index));

        for &b in builtin_docs_for_name(call_ctx.callee) {
            let matches_recv = match (call_ctx.receiver, &b.receiver) {
                (None, None) => true,
                (None, Some(r)) if r == "Node" => true,
                (Some(_), Some(r)) => match inferred_recv_type {
                    Some(inferred) => r == inferred,
                    None => true,
                },
                _ => false,
            };
            if matches_recv {
                let label = match &b.receiver {
                    Some(r) => format!("{r}.{}", b.signature),
                    None => b.signature.clone(),
                };
                signatures.push(GdSignatureInfo {
                    label,
                    documentation: Some(b.doc.clone()),
                    parameters: parse_sig_params(&b.signature),
                });
            }
        }

        if signatures.is_empty() {
            return None;
        }

        Some(GdSignatureHelp {
            signatures,
            active_signature: 0,
            active_parameter: call_ctx.active_parameter,
        })
    }

    fn build_index(&self, source: &str) -> DocumentIndex {
        let mut symbols: Vec<GdSymbol> = Vec::new();
        let mut func_scopes: Vec<(String, usize, usize)> = Vec::new();
        let mut static_funcs = HashSet::new();
        let mut var_type_names = BTreeMap::new();
        let mut top_decls = BTreeMap::new();
        let mut local_decls: BTreeMap<String, BTreeMap<String, (GdSymbolKind, GdRange)>> =
            BTreeMap::new();

        let mut active_func_idx: Option<usize> = None;
        let mut pending_export_or_onready = false;
        let mut total_lines = 0usize;

        for (idx, raw_line) in source.lines().enumerate() {
            let line_num = idx + 1;
            total_lines = line_num;
            let code = strip_comment_preserve(raw_line);
            let trimmed = code.trim();

            if trimmed.is_empty() {
                continue;
            }

            let indent = raw_line.len() - raw_line.trim_start().len();
            if indent == 0
                && active_func_idx.take().is_some()
                && let Some(scope) = func_scopes.last_mut()
            {
                scope.2 = line_num.saturating_sub(1);
            }

            let col_start = raw_line[..indent].chars().count() + 1;
            let line_range = line_span(line_num, col_start, col_start + trimmed.chars().count());

            let mut push_top = |name: String, kind: GdSymbolKind, detail: String| {
                let id_range = ident_range_on_line(raw_line, line_num, &name, line_range);
                top_decls.insert(name.clone(), (kind, id_range));
                symbols.push(GdSymbol {
                    name,
                    kind,
                    detail: Some(detail),
                    range: line_range,
                    children: Vec::new(),
                });
            };

            if indent == 0 {
                if trimmed.starts_with("@icon(") {
                    continue;
                }

                if let Some(rest) = trimmed.strip_prefix("class_name ") {
                    push_top(
                        rest.trim().to_string(),
                        GdSymbolKind::Class,
                        "class declaration".into(),
                    );
                    pending_export_or_onready = false;
                    continue;
                }

                if let Some(rest) = trimmed.strip_prefix("signal ") {
                    let name = rest.split('(').next().unwrap_or(rest).trim().to_string();
                    push_top(name, GdSymbolKind::Signal, rest.trim().to_string());
                    pending_export_or_onready = false;
                    continue;
                }

                if let Some(rest) = trimmed.strip_prefix("const ") {
                    let name = rest
                        .split(['=', ':'])
                        .next()
                        .unwrap_or(rest)
                        .trim()
                        .to_string();
                    if let Some(ty) = extract_declared_type(rest) {
                        var_type_names.insert(name.clone(), ty);
                    }
                    push_top(name, GdSymbolKind::Constant, rest.trim().to_string());
                    pending_export_or_onready = false;
                    continue;
                }

                if let Some(rest) = trimmed.strip_prefix("enum ") {
                    let name = rest.split('{').next().unwrap_or(rest).trim().to_string();
                    if !name.is_empty() {
                        push_top(name, GdSymbolKind::Enum, "enum definition".into());
                    }
                    pending_export_or_onready = false;
                    continue;
                }

                if trimmed.starts_with("@export") || trimmed.starts_with("@onready") {
                    if let Some(v_idx) = trimmed.find("var ") {
                        let var_part = &trimmed[v_idx + 4..];
                        let name = var_part
                            .split([':', '='])
                            .next()
                            .unwrap_or(var_part)
                            .trim()
                            .to_string();
                        if let Some(ty) = extract_declared_type(var_part) {
                            var_type_names.insert(name.clone(), ty);
                        }
                        push_top(name, GdSymbolKind::Property, trimmed.to_string());
                        pending_export_or_onready = false;
                    } else {
                        pending_export_or_onready = true;
                    }
                    continue;
                }

                if let Some(rest) = trimmed.strip_prefix("var ") {
                    let name = rest
                        .split([':', '='])
                        .next()
                        .unwrap_or(rest)
                        .trim()
                        .to_string();
                    let kind = if pending_export_or_onready {
                        GdSymbolKind::Property
                    } else {
                        GdSymbolKind::Variable
                    };
                    if let Some(ty) = extract_declared_type(rest) {
                        var_type_names.insert(name.clone(), ty);
                    }
                    push_top(name, kind, rest.trim().to_string());
                    pending_export_or_onready = false;
                    continue;
                }

                pending_export_or_onready = false;

                let func_header = trimmed
                    .strip_prefix("static func ")
                    .map(|r| (r, true))
                    .or_else(|| trimmed.strip_prefix("func ").map(|r| (r, false)));

                if let Some((rest, is_static)) = func_header {
                    let clean_decl = rest.trim_end_matches(':').trim();
                    let func_name = clean_decl
                        .split('(')
                        .next()
                        .unwrap_or(clean_decl)
                        .trim()
                        .to_string();
                    if is_static {
                        static_funcs.insert(func_name.clone());
                    }
                    let id_range = ident_range_on_line(raw_line, line_num, &func_name, line_range);
                    top_decls.insert(func_name.clone(), (GdSymbolKind::Function, id_range));

                    let mut children = Vec::new();
                    if let Some(open) = clean_decl.find('(')
                        && let Some(close) = clean_decl.rfind(')')
                    {
                        let p_str = &clean_decl[open + 1..close];
                        let paren_base_col = raw_line
                            .find('(')
                            .map(|b| raw_line[..b].chars().count() + 2)
                            .unwrap_or(col_start);
                        let mut search_from = 0usize;
                        let fn_locals = local_decls.entry(func_name.clone()).or_default();
                        for p in split_top_level_commas(p_str) {
                            let p_clean = p.trim();
                            if p_clean.is_empty() {
                                continue;
                            }
                            let p_name = p_clean.split([':', '=']).next().unwrap_or(p_clean).trim();
                            let rel_offset = p_str[search_from..]
                                .find(p_name)
                                .map(|o| search_from + o)
                                .unwrap_or(search_from);
                            let p_col = paren_base_col + p_str[..rel_offset].chars().count();
                            search_from = rel_offset + p_name.len();
                            let p_range =
                                line_span(line_num, p_col, p_col + p_name.chars().count());
                            if let Some(ty) = extract_declared_type(p_clean) {
                                var_type_names.insert(p_name.to_string(), ty);
                            }
                            fn_locals
                                .insert(p_name.to_string(), (GdSymbolKind::Parameter, p_range));
                            children.push(GdSymbol {
                                name: p_name.to_string(),
                                kind: GdSymbolKind::Parameter,
                                detail: Some(p_clean.to_string()),
                                range: p_range,
                                children: Vec::new(),
                            });
                        }
                    }

                    let detail = if is_static {
                        format!("static func {clean_decl}")
                    } else {
                        clean_decl.to_string()
                    };
                    symbols.push(GdSymbol {
                        name: func_name.clone(),
                        kind: GdSymbolKind::Function,
                        detail: Some(detail),
                        range: line_range,
                        children,
                    });
                    active_func_idx = Some(symbols.len() - 1);
                    func_scopes.push((func_name, line_num, usize::MAX));
                }
            } else if let Some(f_idx) = active_func_idx
                && let Some(rest) = trimmed.strip_prefix("var ")
            {
                let var_name = rest
                    .split([':', '='])
                    .next()
                    .unwrap_or(rest)
                    .trim()
                    .to_string();
                if !var_name.is_empty()
                    && var_name
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                {
                    let id_range = ident_range_on_line(raw_line, line_num, &var_name, line_range);
                    if let Some(ty) = extract_declared_type(rest) {
                        var_type_names.insert(var_name.clone(), ty);
                    }
                    local_decls
                        .entry(symbols[f_idx].name.clone())
                        .or_default()
                        .insert(var_name.clone(), (GdSymbolKind::Variable, id_range));
                    symbols[f_idx].children.push(GdSymbol {
                        name: var_name,
                        kind: GdSymbolKind::Variable,
                        detail: Some(rest.trim().to_string()),
                        range: id_range,
                        children: Vec::new(),
                    });
                }
            }
        }

        if active_func_idx.is_some()
            && let Some(scope) = func_scopes.last_mut()
        {
            scope.2 = total_lines;
        }

        DocumentIndex {
            symbols,
            func_scopes,
            static_funcs,
            var_type_names,
            top_decls,
            local_decls,
        }
    }
}

impl DocumentIndex {
    fn enclosing_func(&self, line: usize) -> Option<&str> {
        let idx = self
            .func_scopes
            .partition_point(|(_, start, _)| *start <= line);
        let (name, start, end) = idx.checked_sub(1).and_then(|i| self.func_scopes.get(i))?;
        if line >= *start && line <= *end {
            Some(name.as_str())
        } else {
            None
        }
    }

    #[inline]
    fn get_top(&self, name: &str) -> Option<(GdSymbolKind, GdRange)> {
        self.top_decls.get(name).copied()
    }

    #[inline]
    fn get_local(&self, func_name: &str, name: &str) -> Option<(GdSymbolKind, GdRange)> {
        self.local_decls
            .get(func_name)
            .and_then(|locals| locals.get(name))
            .copied()
    }
}

fn resolve_word_with_index(
    index: &DocumentIndex,
    word: &str,
    ref_range: GdRange,
    line: usize,
) -> Option<(GdSymbolRef, GdRange)> {
    if word.starts_with('@') || is_keyword(word) {
        return None;
    }

    if let Some(func_name) = index.enclosing_func(line)
        && let Some((kind, decl_range)) = index.get_local(func_name, word)
    {
        return Some((
            GdSymbolRef {
                name: word.to_string(),
                range: ref_range,
                kind,
                container: Some(func_name.to_string()),
                is_declaration: ref_range == decl_range,
            },
            decl_range,
        ));
    }

    if let Some((kind, decl_range)) = index.get_top(word) {
        return Some((
            GdSymbolRef {
                name: word.to_string(),
                range: ref_range,
                kind,
                container: None,
                is_declaration: ref_range == decl_range,
            },
            decl_range,
        ));
    }

    None
}

struct ActiveCallContext<'a> {
    receiver: Option<&'a str>,
    callee: &'a str,
    active_parameter: usize,
}

fn find_enclosing_call(prefix: &str) -> Option<ActiveCallContext<'_>> {
    let bytes = prefix.as_bytes();
    let mut depth_paren: i32 = 0;
    let mut depth_bracket: i32 = 0;
    let mut depth_brace: i32 = 0;
    let mut in_quote = false;
    let mut quote_char = b'"';
    let mut commas = 0usize;
    let mut open_paren_byte = None;

    // Walk backward from cursor to find the innermost unclosed `(`
    let mut i = bytes.len();
    while i > 0 {
        i -= 1;
        let b = bytes[i];
        if (b == b'"' || b == b'\'') && (i == 0 || bytes[i - 1] != b'\\') {
            if !in_quote {
                in_quote = true;
                quote_char = b;
            } else if b == quote_char {
                in_quote = false;
            }
            continue;
        }
        if in_quote {
            continue;
        }
        match b {
            b')' => depth_paren += 1,
            b'(' => {
                if depth_paren == 0 && depth_bracket == 0 && depth_brace == 0 {
                    open_paren_byte = Some(i);
                    break;
                }
                depth_paren -= 1;
            }
            b']' => depth_bracket += 1,
            b'[' => depth_bracket = (depth_bracket - 1).max(0),
            b'}' => depth_brace += 1,
            b'{' => depth_brace = (depth_brace - 1).max(0),
            b',' if depth_paren == 0 && depth_bracket == 0 && depth_brace == 0 => {
                commas += 1;
            }
            _ => {}
        }
    }

    let open = open_paren_byte?;
    let before = prefix[..open].trim_end();
    if before.is_empty() {
        return None;
    }

    // Extract callee identifier right before `(`
    let (start, callee) = trailing_ident(before);
    if callee.is_empty() || is_keyword(callee) {
        return None;
    }

    // Check if preceded by `.` (method call: `receiver.callee(`)
    let before_callee = before[..start].trim_end();
    let receiver = before_callee.strip_suffix('.').map(|after_strip| {
        let recv_src = after_strip.trim_end();
        let (_, r) = trailing_ident(recv_src);
        if !r.is_empty() {
            r
        } else if recv_src.ends_with('"') || recv_src.ends_with('\'') {
            "__string_lit__"
        } else if recv_src.ends_with(']') {
            "__array_lit__"
        } else if recv_src.ends_with('}') {
            "__dict_lit__"
        } else {
            ""
        }
    });

    Some(ActiveCallContext {
        receiver,
        callee,
        active_parameter: commas,
    })
}

fn infer_receiver_type<'a>(receiver: &'a str, index: &'a DocumentIndex) -> Option<&'a str> {
    match receiver {
        "__string_lit__" => Some("String"),
        "__array_lit__" => Some("Array"),
        "__dict_lit__" => Some("Dictionary"),
        "self" => Some("Node"),
        _ if is_builtin_type(receiver) => Some(receiver),
        _ => index
            .var_type_names
            .get(receiver)
            .map(|ty| ty.split('[').next().unwrap_or(ty).trim()),
    }
}

fn parse_sig_params(sig: &str) -> Vec<GdParameterInfo> {
    let Some(open) = sig.find('(') else {
        return Vec::new();
    };
    let Some(close) = sig.rfind(')') else {
        return Vec::new();
    };
    let inner = sig[open + 1..close].trim();
    if inner.is_empty() {
        return Vec::new();
    }
    split_top_level_commas(inner)
        .into_iter()
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(|p| GdParameterInfo {
            label: p.to_string(),
            documentation: None,
        })
        .collect()
}

fn classify_semantic_word(
    word: &str,
    line: usize,
    col: usize,
    prev_is_dot: bool,
    next_is_paren: bool,
    enclosing_func: Option<&str>,
    index: &DocumentIndex,
) -> (GdSemanticTokenType, u32) {
    if is_keyword(word) {
        return (GdSemanticTokenType::Keyword, 0);
    }
    if is_builtin_type(word) {
        return (
            GdSemanticTokenType::Type,
            GdSemanticTokenModifier::DefaultLibrary.bit(),
        );
    }

    // Check function-local scope first (zero-alloc lookup)
    if let Some(fn_name) = enclosing_func
        && let Some((kind, decl_range)) = index.get_local(fn_name, word)
    {
        let is_decl = decl_range.start.line == line && decl_range.start.col == col;
        let mods = if is_decl {
            GdSemanticTokenModifier::Declaration.bit()
        } else {
            0
        };
        let tt = match kind {
            GdSymbolKind::Parameter => GdSemanticTokenType::Parameter,
            _ => GdSemanticTokenType::Variable,
        };
        return (tt, mods);
    }

    // Check top-level document declarations (zero-alloc lookup)
    if let Some((kind, decl_range)) = index.get_top(word) {
        let is_decl = decl_range.start.line == line && decl_range.start.col == col;
        let mut mods = if is_decl {
            GdSemanticTokenModifier::Declaration.bit()
        } else {
            0
        };
        let tt = match kind {
            GdSymbolKind::Class => GdSemanticTokenType::Class,
            GdSymbolKind::Function => {
                if index.static_funcs.contains(word) {
                    mods |= GdSemanticTokenModifier::Static.bit();
                }
                GdSemanticTokenType::Function
            }
            GdSymbolKind::Constant => {
                mods |= GdSemanticTokenModifier::Readonly.bit();
                GdSemanticTokenType::Constant
            }
            GdSymbolKind::Property => GdSemanticTokenType::Property,
            GdSymbolKind::Signal => GdSemanticTokenType::Signal,
            GdSymbolKind::Enum => GdSemanticTokenType::Enum,
            GdSymbolKind::Variable | GdSymbolKind::Parameter => GdSemanticTokenType::Variable,
        };
        return (tt, mods);
    }

    // O(1) builtin catalog lookup
    if is_known_builtin(word) {
        let tt = if prev_is_dot {
            GdSemanticTokenType::Method
        } else {
            GdSemanticTokenType::Function
        };
        return (tt, GdSemanticTokenModifier::DefaultLibrary.bit());
    }

    if prev_is_dot && next_is_paren {
        return (GdSemanticTokenType::Method, 0);
    }
    if prev_is_dot {
        return (GdSemanticTokenType::Property, 0);
    }
    if next_is_paren {
        return (GdSemanticTokenType::Function, 0);
    }

    (GdSemanticTokenType::Variable, 0)
}

fn find_symbol_detail<'a>(
    symbols: &'a [GdSymbol],
    name: &str,
    container: Option<&str>,
) -> Option<&'a str> {
    if let Some(parent_name) = container {
        for sym in symbols {
            if sym.name == parent_name {
                for child in &sym.children {
                    if child.name == name {
                        return child.detail.as_deref();
                    }
                }
            }
        }
    }
    symbols
        .iter()
        .find(|s| s.name == name)
        .and_then(|s| s.detail.as_deref())
}

/// Zero-allocation streaming UTF-8 identifier scanner (skips comments, strings, and annotations).
/// Stops early when `f` returns `false`.
fn for_each_line_ident(raw_line: &str, line_num: usize, mut f: impl FnMut(&str, GdRange) -> bool) {
    let mut iter = raw_line.char_indices().enumerate().peekable();
    while let Some((ci, (byte_pos, ch))) = iter.next() {
        if ch == '#' {
            break;
        }
        if ch == '"' || ch == '\'' {
            let quote = ch;
            while let Some((_, (_, c))) = iter.next() {
                if c == '\\' {
                    let _ = iter.next();
                    continue;
                }
                if c == quote {
                    break;
                }
            }
            continue;
        }
        if ch == '@' {
            while iter
                .next_if(|&(_, (_, c))| c.is_ascii_alphanumeric() || c == '_')
                .is_some()
            {}
            continue;
        }
        if ch.is_ascii_alphabetic() || ch == '_' {
            let mut end_ci = ci + 1;
            let mut end_byte = byte_pos + ch.len_utf8();
            while let Some((nci, (nbi, nc))) =
                iter.next_if(|&(_, (_, c))| c.is_ascii_alphanumeric() || c == '_')
            {
                end_ci = nci + 1;
                end_byte = nbi + nc.len_utf8();
            }
            if !f(
                &raw_line[byte_pos..end_byte],
                line_span(line_num, ci + 1, end_ci + 1),
            ) {
                break;
            }
        }
    }
}

#[inline]
const fn line_span(line: usize, start_col: usize, end_col: usize) -> GdRange {
    GdRange {
        start: GdPosition {
            line,
            col: start_col,
        },
        end: GdPosition { line, col: end_col },
    }
}

fn trailing_ident(s: &str) -> (usize, &str) {
    let mut start = s.len();
    for (idx, ch) in s.char_indices().rev() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            start = idx;
        } else {
            break;
        }
    }
    (start, &s[start..])
}

fn ident_range_on_line(raw_line: &str, line_num: usize, ident: &str, fallback: GdRange) -> GdRange {
    let mut found_range = fallback;
    for_each_line_ident(raw_line, line_num, |found, range| {
        if found == ident {
            found_range = range;
            false
        } else {
            true
        }
    });
    found_range
}

fn find_char_col(line: &str, needle: &str) -> Option<usize> {
    let byte_idx = line.find(needle)?;
    Some(line[..byte_idx].chars().count() + 1)
}

fn char_col_to_byte_end(line: &str, col: usize) -> usize {
    if col == 0 {
        return 0;
    }
    for (char_idx, (byte_idx, ch)) in line.char_indices().enumerate() {
        if char_idx + 1 == col {
            return byte_idx + ch.len_utf8();
        }
    }
    line.len()
}

fn extract_declared_type(decl: &str) -> Option<String> {
    let before_eq = decl.split('=').next().unwrap_or(decl);
    let col = before_eq.find(':')?;
    let ty = before_eq[col + 1..].trim();
    (!ty.is_empty()).then(|| ty.to_string())
}

/// Visits every byte index outside single/double-quoted string literals; stops early if `f` returns `false`.
fn for_each_unquoted_byte(s: &str, mut f: impl FnMut(usize, u8) -> bool) {
    let mut in_quote = false;
    let mut quote_char = b'"';
    let bytes = s.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if (b == b'"' || b == b'\'') && (idx == 0 || bytes[idx - 1] != b'\\') {
            if !in_quote {
                in_quote = true;
                quote_char = b;
            } else if b == quote_char {
                in_quote = false;
            }
        } else if !in_quote && !f(idx, b) {
            break;
        }
    }
}

fn strip_comment_preserve(line: &str) -> &str {
    let mut end = line.len();
    for_each_unquoted_byte(line, |idx, b| {
        if b == b'#' {
            end = idx;
            false
        } else {
            true
        }
    });
    &line[..end]
}

fn count_parens_outside_strings(s: &str) -> (usize, usize) {
    let (mut open, mut close) = (0usize, 0usize);
    for_each_unquoted_byte(s, |_, b| {
        match b {
            b'(' => open += 1,
            b')' => close += 1,
            _ => {}
        }
        true
    });
    (open, close)
}

fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for_each_unquoted_byte(s, |idx, b| {
        match b {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                out.push(&s[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
        true
    });
    if start <= s.len() {
        out.push(&s[start..]);
    }
    out
}

fn extract_word_with_range(source: &str, line: usize, col: usize) -> Option<(&str, GdRange)> {
    let cur_line = line.checked_sub(1).and_then(|i| source.lines().nth(i))?;
    if cur_line.is_empty() {
        return None;
    }

    let target_col = col.saturating_sub(1);
    let (mut col_idx, mut col_byte) = (0usize, 0usize);
    for (ci, (bi, _)) in cur_line.char_indices().enumerate() {
        (col_idx, col_byte) = (ci, bi);
        if ci == target_col {
            break;
        }
    }

    let (mut start_col, mut start_byte) = (col_idx, col_byte);
    for (bi, ch) in cur_line[..col_byte].char_indices().rev() {
        if is_ident_char(ch) {
            start_col -= 1;
            start_byte = bi;
        } else {
            break;
        }
    }

    let (mut end_col, mut end_byte) = (col_idx, col_byte);
    for (rel_bi, ch) in cur_line[col_byte..].char_indices() {
        if is_ident_char(ch) {
            end_col += 1;
            end_byte = col_byte + rel_bi + ch.len_utf8();
        } else {
            break;
        }
    }

    (start_col < end_col).then(|| {
        (
            &cur_line[start_byte..end_byte],
            line_span(line, start_col + 1, end_col + 1),
        )
    })
}

const ANNOTATIONS: &[(&str, &str)] = &[
    ("export", "Exports property to inspector."),
    ("export_range", "Exports numeric range constraint."),
    ("export_enum", "Exports enumeration selector."),
    ("export_file", "Exports file path picker."),
    ("export_dir", "Exports directory path picker."),
    ("export_multiline", "Exports multi-line string text box."),
    ("export_flags", "Exports bit flag checkboxes."),
    ("onready", "Initializes variable when node is ready."),
    ("tool", "Runs script in the editor."),
    ("icon", "Specifies custom node icon."),
    ("rpc", "Configures remote procedure call mode."),
    ("warning_ignore", "Silences specific compiler warning."),
];

const COMPLETION_KEYWORDS: &[&str] = &[
    "func",
    "static",
    "var",
    "const",
    "signal",
    "extends",
    "class_name",
    "enum",
    "if",
    "elif",
    "else",
    "while",
    "for",
    "match",
    "when",
    "return",
    "pass",
    "await",
    "super",
    "self",
    "true",
    "false",
    "null",
    "and",
    "or",
    "not",
    "in",
    "is",
    "as",
];

#[inline]
fn is_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '@'
}

fn is_builtin_type(s: &str) -> bool {
    matches!(
        s,
        "void"
            | "bool"
            | "int"
            | "float"
            | "String"
            | "StringName"
            | "NodePath"
            | "Vector2"
            | "Vector2i"
            | "Vector3"
            | "Vector3i"
            | "Vector4"
            | "Vector4i"
            | "Color"
            | "Rect2"
            | "Rect2i"
            | "Transform2D"
            | "Transform3D"
            | "Basis"
            | "Quaternion"
            | "Plane"
            | "AABB"
            | "Callable"
            | "Signal"
            | "Array"
            | "Dictionary"
            | "Variant"
            | "Node"
            | "Node2D"
            | "Node3D"
            | "Object"
            | "Resource"
            | "PackedScene"
            | "CharacterBody2D"
            | "CharacterBody3D"
            | "RigidBody2D"
            | "RigidBody3D"
            | "Area2D"
            | "Area3D"
            | "Control"
    )
}

fn is_keyword(s: &str) -> bool {
    matches!(
        s,
        "func"
            | "static"
            | "var"
            | "const"
            | "signal"
            | "extends"
            | "class_name"
            | "enum"
            | "if"
            | "elif"
            | "else"
            | "while"
            | "for"
            | "match"
            | "when"
            | "return"
            | "pass"
            | "await"
            | "super"
            | "self"
            | "true"
            | "false"
            | "null"
            | "and"
            | "or"
            | "not"
            | "in"
            | "is"
            | "as"
            | "break"
            | "continue"
    )
}
