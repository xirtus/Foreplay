//! Shared escape-aware, O(N), depth-capped lexical utilities for Godot 4 `.tscn` and `.tres` text codecs.
//!
//! Eliminates duplicated `Vec<char>` rescans and quote-escaping bugs across `tscn` and `tres`.

use std::collections::BTreeMap;

/// Hard nesting limit for recursive Godot 4 Variant containers (`[...]` / `{...}`).
pub const MAX_NESTING_DEPTH: usize = 64;

/// Incremental O(N) delimiter and quote balance tracker for multiline Godot 4 properties.
///
/// Tracks `(...)`, `[...]`, `{...}`, and double-quoted strings with proper `\"` / `\\`
/// escape state across arbitrary line boundaries without ever allocating or rescanning prior lines.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DelimiterTracker {
    depth_paren: usize,
    depth_bracket: usize,
    depth_brace: usize,
    in_quote: bool,
    escaped: bool,
}

impl DelimiterTracker {
    /// Feeds the next slice (e.g. a single line) into the balance state machine in O(len) time.
    pub fn feed(&mut self, s: &str) {
        for &b in s.as_bytes() {
            if self.in_quote {
                if self.escaped {
                    self.escaped = false;
                } else if b == b'\\' {
                    self.escaped = true;
                } else if b == b'"' {
                    self.in_quote = false;
                }
            } else {
                match b {
                    b'"' => {
                        self.in_quote = true;
                        self.escaped = false;
                    }
                    b'(' => self.depth_paren += 1,
                    b')' => self.depth_paren = self.depth_paren.saturating_sub(1),
                    b'[' => self.depth_bracket += 1,
                    b']' => self.depth_bracket = self.depth_bracket.saturating_sub(1),
                    b'{' => self.depth_brace += 1,
                    b'}' => self.depth_brace = self.depth_brace.saturating_sub(1),
                    _ => {}
                }
            }
        }
    }

    /// Returns `true` when all quotes, parentheses, brackets, and braces are closed.
    #[must_use]
    pub const fn is_balanced(&self) -> bool {
        !self.in_quote
            && self.depth_paren == 0
            && self.depth_bracket == 0
            && self.depth_brace == 0
    }
}

/// Splits the first whitespace-delimited token from the remainder of a section header.
#[must_use]
pub fn split_first_word(s: &str) -> (&str, &str) {
    let s = s.trim();
    if let Some(idx) = s.find(char::is_whitespace) {
        (&s[..idx], s[idx..].trim())
    } else {
        (s, "")
    }
}

/// Parses Godot 4 section header attributes (`key=value` or bare flag) with proper `\"`/`\\` handling.
#[must_use]
pub fn parse_attributes(attrs_str: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    let bytes = attrs_str.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }

        let key_start = i;
        while i < bytes.len() && bytes[i] != b'=' && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let key = attrs_str[key_start..i].to_string();

        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'=' {
            i += 1;
        } else {
            if !key.is_empty() {
                map.insert(key, "true".to_string());
            }
            continue;
        }

        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            map.insert(key, String::new());
            break;
        }

        let val_start = i;
        let mut depth_paren = 0usize;
        let mut depth_bracket = 0usize;
        let mut depth_brace = 0usize;
        let mut in_quote = false;
        let mut escaped = false;

        while i < bytes.len() {
            let b = bytes[i];
            if in_quote {
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == b'"' {
                    in_quote = false;
                }
            } else {
                match b {
                    b'"' => {
                        in_quote = true;
                        escaped = false;
                    }
                    b'(' => depth_paren += 1,
                    b')' => depth_paren = depth_paren.saturating_sub(1),
                    b'[' => depth_bracket += 1,
                    b']' => depth_bracket = depth_bracket.saturating_sub(1),
                    b'{' => depth_brace += 1,
                    b'}' => depth_brace = depth_brace.saturating_sub(1),
                    b if b.is_ascii_whitespace()
                        && depth_paren == 0
                        && depth_bracket == 0
                        && depth_brace == 0 =>
                    {
                        break;
                    }
                    _ => {}
                }
            }
            i += 1;
        }

        map.insert(key, attrs_str[val_start..i].to_string());
    }

    map
}

/// Splits a `key = value` property line on the first unquoted `=`, honoring `\"` and `\\`.
#[must_use]
pub fn split_key_value(line: &str) -> Option<(&str, &str)> {
    let mut in_quote = false;
    let mut escaped = false;
    for (idx, &b) in line.as_bytes().iter().enumerate() {
        if in_quote {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_quote = false;
            }
        } else if b == b'"' {
            in_quote = true;
            escaped = false;
        } else if b == b'=' {
            let k = line[..idx].trim();
            let v = line[idx + 1..].trim();
            return Some((k, v));
        }
    }
    None
}

/// Splits a single dictionary entry `key: value` at top-level `:`, honoring quotes and escapes.
#[must_use]
pub fn split_dict_entry(s: &str) -> Option<(&str, &str)> {
    let mut in_quote = false;
    let mut escaped = false;
    let mut depth_paren = 0usize;
    let mut depth_bracket = 0usize;
    let mut depth_brace = 0usize;

    for (idx, &b) in s.as_bytes().iter().enumerate() {
        if in_quote {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_quote = false;
            }
        } else {
            match b {
                b'"' => {
                    in_quote = true;
                    escaped = false;
                }
                b'(' => depth_paren += 1,
                b')' => depth_paren = depth_paren.saturating_sub(1),
                b'[' => depth_bracket += 1,
                b']' => depth_bracket = depth_bracket.saturating_sub(1),
                b'{' => depth_brace += 1,
                b'}' => depth_brace = depth_brace.saturating_sub(1),
                b':' if depth_paren == 0 && depth_bracket == 0 && depth_brace == 0 => {
                    let k = s[..idx].trim();
                    let v = s[idx + 1..].trim();
                    return Some((k, v));
                }
                _ => {}
            }
        }
    }
    None
}

/// Splits a comma-separated list at depth 0, honoring `\"` and `\\` escapes inside strings.
#[must_use]
pub fn split_comma_separated(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut depth_paren = 0usize;
    let mut depth_bracket = 0usize;
    let mut depth_brace = 0usize;
    let mut in_quote = false;
    let mut escaped = false;

    for (idx, &b) in s.as_bytes().iter().enumerate() {
        if in_quote {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_quote = false;
            }
        } else {
            match b {
                b'"' => {
                    in_quote = true;
                    escaped = false;
                }
                b'(' => depth_paren += 1,
                b')' => depth_paren = depth_paren.saturating_sub(1),
                b'[' => depth_bracket += 1,
                b']' => depth_bracket = depth_bracket.saturating_sub(1),
                b'{' => depth_brace += 1,
                b'}' => depth_brace = depth_brace.saturating_sub(1),
                b',' if depth_paren == 0 && depth_bracket == 0 && depth_brace == 0 => {
                    parts.push(s[start..idx].trim());
                    start = idx + 1;
                }
                _ => {}
            }
        }
    }

    if start < s.len() {
        let rest = s[start..].trim();
        if !rest.is_empty() {
            parts.push(rest);
        }
    }

    parts
}

/// Verifies that `s` is a single complete double-quoted string literal (`"..."`) with balanced
/// escapes and returns the raw inner slice (ready for [`unescape_godot_string`]).
#[must_use]
pub fn strip_quoted_literal(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    if bytes.len() < 2 || bytes[0] != b'"' {
        return None;
    }
    let mut escaped = false;
    for (idx, &b) in bytes.iter().enumerate().skip(1) {
        if escaped {
            escaped = false;
        } else if b == b'\\' {
            escaped = true;
        } else if b == b'"' {
            return if idx == bytes.len() - 1 {
                Some(&s[1..bytes.len() - 1])
            } else {
                None
            };
        }
    }
    None
}

/// Unquotes an attribute or key token (`"..."` or bare token) with full Godot escape decoding.
#[must_use]
pub fn unquote_godot_token(s: &str) -> String {
    let trimmed = s.trim();
    if let Some(inner) = strip_quoted_literal(trimmed) {
        unescape_godot_string(inner)
    } else {
        unescape_godot_string(trimmed.trim_matches('"'))
    }
}

/// Escapes a string into Godot 4 text literal form.
#[must_use]
pub fn escape_godot_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            other => out.push(other),
        }
    }
    out
}

/// Decodes Godot 4 escape sequences inside a string literal body.
#[must_use]
pub fn unescape_godot_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(next) = chars.next() {
                match next {
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    'r' => out.push('\r'),
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    other => {
                        out.push('\\');
                        out.push(other);
                    }
                }
            } else {
                out.push('\\');
            }
        } else {
            out.push(c);
        }
    }
    out
}
